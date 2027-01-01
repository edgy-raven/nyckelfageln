"""Action-conditioned settlements and policy values."""

import math

import numpy
import tensorflow as tf

from log_dataset import scoring
from model import (
    actions,
    beliefs,
    boundary,
    head_features,
    input_features,
    joint_settlement,
    losses,
    payment_scoring,
)

STATISTICS_CHUNK = 128


def ron_points(dealer):
    factors = tf.cast(
        tf.cast(dealer, tf.int32)[:, None] == tf.range(1, 4), tf.int32
    )
    return tf.gather(
        tf.constant(payment_scoring.PAYMENTS_BY_FACTOR[2:], tf.float32), factors
    )


def ron_cost(logits, claims, public):
    """Expected ordinary deal-in cost in 10k points. Count honba once."""
    amounts = tf.reduce_sum(
        tf.nn.softmax(logits) * ron_points(public["dealer"]), -1
    )
    events = tf.constant(joint_settlement.EVENT_CLAIMS[:6, :3], tf.float32)
    points = tf.matmul(amounts, events, transpose_b=True)
    points += 300.0 * tf.cast(public["honba"], tf.float32)[:, None]
    ordinary = (
        tf.matmul(
            tf.cast(public["pao_payer"][:, 1:] >= 0, tf.float32),
            events,
            transpose_b=True,
        )
        == 0
    )
    return (
        tf.reduce_sum(
            tf.where(ordinary, claims * points, 0.0), -1, keepdims=True
        )
        / 10000.0
    )


def paired_errors(values, labels):
    """One squared difference per adjacent pair of identified outcomes."""
    active = labels["paired"] & labels["q_identified"] & (labels["valid"] > 0)
    valid = active[::2] & active[1::2]
    residual = values - labels["q_target"]
    error = tf.square(residual[::2] - residual[1::2])
    return tf.repeat(tf.where(valid, 0.5 * error, 0.0), 2)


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
            input_features.gather(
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
    response = (
        input_features.gather(features["decision_phase"], selected[:, 0]) == 1
    )
    hands = tf.stack(
        [
            selected[:, 0],
            tf.cast(
                input_features.gather(
                    actions.candidate_hand_indices(features), selected, nd=True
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
        * input_features.gather(
            tf.cast(features["dora_multiplicity"], tf.float32), selected[:, 0]
        )
        + melds[..., 5],
        axis=1,
    )
    for name, values in (
        (
            "public_fu",
            input_features.gather(
                tf.cast(features["candidate_fu"], tf.float32), hands, nd=True
            ),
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
        input_features.gather(features["trigger_tile_id"], selected[:, 0]),
        tf.int32,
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
                input_features.gather(
                    features["trigger_source"], selected[:, 0]
                ),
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
            & (
                input_features.gather(features["riichi_state"], selected[:, 0])
                == 1
            )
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
        input_features.gather(
            features["discard_abort"],
            tf.stack(
                [selected[:, 0], tf.cast(declaration, tf.int32), tile],
                axis=1,
            ),
            nd=True,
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
                input_features.gather(
                    features["trigger_source"], selected[:, 0]
                ),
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
            & (
                input_features.gather(
                    features["live_wall_count"], selected[:, 0]
                )
                == 0
            ),
            1,
            0,
        ),
    )
    public["ending_tenpai"] = tf.concat(
        [
            tf.cast(
                input_features.gather(
                    features["discard_action_all_shanten"],
                    tf.stack([selected[:, 0], tile], axis=1),
                    nd=True,
                )
                == 1,
                tf.int32,
            )[:, None],
            tf.where(public["tenpai_required"][:, 1:], 1, -1),
        ],
        axis=1,
    )
    public["immediate_event_legal"] = boundary.legal(features, selected)[:, 1:]
    public["immediate_bank_legal"] = boundary.immediate_deposit_legal(
        features, selected
    )
    public["resolved_deposits"] = boundary.resolved_deposits(features, selected)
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
                    input_features.gather(
                        inputs["riichi_state"], selected[:, 0]
                    ),
                    tf.float32,
                )
                / 2,
                tf.cast(
                    input_features.gather(
                        inputs["ippatsu_alive"], selected[:, 0]
                    ),
                    tf.float32,
                ),
                tf.cast(
                    input_features.gather(
                        inputs["opponent_called_tile_count"], selected[:, 0]
                    ),
                    tf.float32,
                )
                / 16,
                tf.cast(
                    input_features.gather(
                        inputs["opponent_discard_count"], selected[:, 0]
                    ),
                    tf.float32,
                )
                / 24,
                tf.one_hot(
                    tf.cast(
                        input_features.gather(
                            inputs["dealer_relative_seat"], selected[:, 0]
                        ),
                        tf.int32,
                    ),
                    4,
                ),
                *[
                    tf.cast(
                        input_features.gather(
                            inputs[name], tile_indices, nd=True
                        ),
                        tf.float32,
                    )[:, None]
                    * has_tile
                    / 4
                    for name in (
                        "known_unavailable_counts",
                        "dora_multiplicity",
                    )
                ],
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
                    input_features.gather(
                        actions.candidate_hand_indices(inputs),
                        selected,
                        nd=True,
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
            input_features.gather(
                tf.cast(inputs["candidate_hand_red"], tf.float32),
                hands,
                nd=True,
            ),
            axis=-1,
        ) + tf.reduce_sum(melds[:, :, 5], axis=-1)
        counts = input_features.gather(
            tf.cast(inputs["candidate_hand_counts"], tf.float32), hands, nd=True
        ) + meld_tile_counts(melds)
        dora = (
            tf.reduce_sum(
                counts
                * tf.cast(
                    input_features.gather(
                        inputs["dora_multiplicity"], selected[:, 0]
                    ),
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
                            input_features.gather(
                                inputs["live_wall_count"], selected[:, 0]
                            ),
                            tf.float32,
                        )
                        / 70,
                        tf.reduce_sum(
                            4
                            - tf.cast(
                                input_features.gather(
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
        inputs, opponent_rows, selected = values
        players = tf.concat(
            [
                tf.broadcast_to(
                    tf.constant([1.0, 0.0, 0.0, 0.0])[None, :, None],
                    (tf.shape(opponent_rows)[0], 4, 1),
                ),
                tf.concat(
                    [
                        tf.zeros_like(opponent_rows[:, :1]),
                        tf.cast(opponent_rows, tf.float32),
                    ],
                    axis=1,
                ),
                tf.concat(
                    [
                        input_features.gather(
                            input_features.field_features(name, inputs[name]),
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
                                input_features.gather(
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
        response = (
            input_features.gather(inputs["decision_phase"], selected[:, 0]) == 1
        )
        source = tf.where(
            response,
            tf.cast(
                input_features.gather(inputs["trigger_source"], selected[:, 0]),
                tf.int32,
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
                        input_features.gather(
                            inputs["live_wall_count"], selected[:, 0]
                        )
                        > 0
                    )[:, None]
                    & (tf.range(4)[None] == (source[:, None] + 1) % 4)
                    & (
                        input_features.gather(
                            inputs["riichi_state"], selected[:, 0]
                        )
                        == 0
                    ),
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
        return tf.concat(
            [
                shanten,
                shanten[..., :1] * ukeire[:, :, 0],
                tf.reduce_sum(shanten[..., None] * ukeire, axis=2),
                counts,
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

    def __init__(
        self,
        belief_offset,
        player_width,
        engineered_width,
    ):
        super().__init__(
            name=("payment_critic"),
            dtype="float32",
            autocast=False,
        )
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
                        1920, activation="gelu", dtype="float32"
                    ),
                    tf.keras.layers.Dense(
                        384, kernel_initializer="zeros", dtype="float32"
                    ),
                ],
                name=f"critic_refinement_{block}",
            )
            for block in range(2)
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
                tf.keras.layers.Dense(
                    (len(joint_settlement.EVENTS) + 1),
                    name="value",
                    dtype="float32",
                ),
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

        self.q_fusion = tf.keras.Sequential(
            [
                tf.keras.layers.LayerNormalization(
                    name="fusion_norm", dtype="float32"
                ),
                tf.keras.layers.Dense(
                    768,
                    activation="gelu",
                    name="fusion_hidden",
                    dtype="float32",
                ),
                tf.keras.layers.Dense(
                    384,
                    kernel_initializer="zeros",
                    name="fusion_output",
                    dtype="float32",
                ),
            ],
            name="early_q_fusion",
        )

        self.boundary_gate = tf.keras.layers.Dense(
            len(joint_settlement.EVENTS) + 1,
            kernel_initializer="zeros",
            name="boundary_gate",
            dtype="float32",
        )
        self.immediate_score = tf.keras.layers.Dense(
            len(payment_scoring.SCORES),
            name="immediate_score",
            dtype="float32",
        )
        self.immediate_deposit = tf.keras.layers.Dense(
            1,
            name="immediate_deposit",
            dtype="float32",
        )
        self.immediate_pao = tf.keras.layers.Dense(
            1,
            name="immediate_pao",
            dtype="float32",
        )

    def build(self, input_shape):
        super().build(input_shape)

    def context(self, state):
        state = state[:, :-512]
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
                        float(bool(winners & (1 << seat))),
                        float(kind < 2 and source == seat),
                        float(
                            ready if kind == 4 else bool(ready & (1 << seat))
                        ),
                    ]
                    for seat in range(4)
                ]
                for kind, source, winners, ready in (
                    joint_settlement.READOUT_EVENTS
                )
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
        actor_state = state[:, -512:]
        state = state[:, :-512]
        inputs = tf.concat(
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

        inputs = tf.concat([inputs, actor_state], axis=-1)
        return inputs

    def q_events(self, state, hidden, players):
        hidden = hidden + self.q_fusion(
            tf.concat([hidden, state[:, -512:]], axis=-1)
        )
        return self.event_contexts(hidden, players)[0]

    def split_state(self, state):
        width = len(joint_settlement.EVENTS) + 1
        return (
            state[:, : -(width + 3)],
            state[:, -width:] > 0,
            state[:, -(width + 3) : -width],
        )

    def value_components(
        self, state, hidden, players, legal, ron, include_q=True
    ):
        events = self.q_events(state, hidden, players)
        value_inputs = self.q_inputs(state, events)
        if not self.q_head.built:
            self.q_head.build(value_inputs.shape)
        value_hidden = self.q_head.layers[0](value_inputs)
        logits = self.boundary_gate(tf.concat([value_hidden, ron], axis=-1))
        masked = tf.where(legal, logits, -1e9)
        probability = tf.nn.softmax(masked) * tf.cast(legal, tf.float32)
        result = {
            "boundary_logits": masked,
            "boundary_legal": legal,
            "boundary_probability": probability,
        }
        if include_q:
            # Conditional Q trains decision features, not the prediction trunk.
            q_events = self.q_events(
                state, tf.stop_gradient(hidden), tf.stop_gradient(players)
            )
            fixed = tf.concat(
                [tf.stop_gradient(state[:, :-512]), state[:, -512:]], axis=-1
            )
            q_hidden = self.q_head.layers[0](self.q_inputs(fixed, q_events))
            values = self.q_head.layers[1](q_hidden)
            result["conditional_q"] = values
            result["action_q"] = tf.reduce_sum(
                tf.stop_gradient(probability) * values, axis=-1
            )
        return result

    def action_components(self, state):
        state, legal, ron = self.split_state(state)
        hidden, players = self.context(state)
        return self.value_components(state, hidden, players, legal, ron)

    def policy_components(
        self, state, survival_legal, include_q=True, public=None
    ):
        """Outcome beliefs; impossible survival has no conditional law."""
        state, legal, ron = self.split_state(state)
        hidden, players = self.context(state)
        components = self.value_components(
            state=state,
            hidden=hidden,
            players=players,
            legal=legal,
            ron=ron,
            include_q=include_q,
        )
        event, _ = self.event_contexts(hidden, players)
        logits = tf.linalg.matmul(
            self.event(event)[..., 0],
            tf.constant(EVENT_READOUTS),
            transpose_b=True,
        )
        components["survival_event_probability"] = tf.nn.softmax(
            tf.where(survival_legal, logits, -1e9)
        ) * tf.cast(legal[:, :1], tf.float32)
        if public is not None:
            logits = self.discard_scores(players, public)
            claims = components["boundary_probability"][:, 1:7]
            components["ron_cost"] = ron_cost(logits, claims, public)
        return components

    def action_q(self, state):
        """Shared immediate-ending/survival mixture in fixed J units."""
        return self.action_components(state)["action_q"]

    def event_logits(self, state):
        state, _, _ = self.split_state(state)
        hidden, players = self.context(state)
        event, _ = self.event_contexts(hidden, players)
        return tf.linalg.matmul(
            self.event(event)[..., 0],
            tf.constant(EVENT_READOUTS),
            transpose_b=True,
        )

    def score_cells(self, players, inputs, heads):
        return self.cell_state(
            tf.concat(
                [
                    tf.gather(
                        players,
                        [scoring.CELLS[cell][2] for cell in heads],
                        axis=1,
                    ),
                    tf.gather(
                        players,
                        [scoring.CELLS[cell][1] for cell in heads],
                        axis=1,
                    )
                    * tf.constant(
                        [cell < 12 for cell in heads],
                        tf.float32,
                    )[None, :, None],
                    *[
                        input_features.gather(
                            tf.cast(inputs[name], tf.float32),
                            [scoring.CELLS[cell][2] for cell in heads],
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
                            [scoring.CELLS[cell][0] for cell in heads],
                            2,
                        )[None],
                        (tf.shape(players)[0], len(heads), 2),
                    ),
                ],
                axis=-1,
            )
        )

    def discard_scores(self, players, public):
        """Same three self-paid ron cells as the immediate settlement law."""
        cells = self.score_cells(
            players, public, joint_settlement.SCORE_HEADS[:3]
        )
        logits = payment_scoring.masked_score_logits(
            logits=self.immediate_score(cells),
            dealer=public["dealer"],
            meld_fu=public["public_fu"],
            opened=public["opened"],
            riichi_required=public["riichi_required"],
            bonus=public["public_bonus"],
            yakuman=public["yakuman_allowed"],
        )
        return tf.where(
            (public["pao_payer"][:, 1:] < 0)[..., None]
            | tf.constant(payment_scoring.SCORE_HAN == 0),
            logits,
            -1e9,
        )

    def distributions(self, inputs):
        """Scored ron/tsumo events, exhaustive masks, abort and bank deposits.

        Twelve ron claimant slots plus four tsumo winners. All three tsumo
        payer shares use exactly the same total han/fu distribution.
        """
        state, boundary_legal, ron = self.split_state(inputs["state"])
        hidden, players = self.context(state)
        shares = [
            cell if cell < 12 else 12 + row[2]
            for cell, row in enumerate(scoring.CELLS[:24])
        ]
        cells = self.score_cells(players, inputs, joint_settlement.SCORE_HEADS)
        # One total han/fu distribution per claim; tsumo payer shares use
        # the same winning-hand prediction and exact payment conversion.
        raw_score = tf.gather(
            self.total_score(cells),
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
                input_features.gather(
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
        components = self.value_components(
            state, hidden, players, boundary_legal, ron
        )
        # Four nagashi readouts generate all nonempty qualifier masks.
        # Sum log-odds; pooled contexts only condition the shared bank law.
        event_logits = tf.linalg.matmul(
            self.event(event)[..., 0],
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
                            input_features.gather(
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
        pao_logits = self.pao(pao_hidden)[..., 0]
        # Winner-as-payer denotes ordinary allocation. Established public
        # liability is deterministic; only future responsibility is learned.
        known_payer = input_features.gather(
            inputs["pao_payer"],
            [scoring.CELLS[cell][2] for cell in joint_settlement.SCORE_HEADS],
            axis=1,
        )
        pao_logits = tf.where(
            tf.where(
                (known_payer >= 0)[..., None],
                known_payer[..., None] == tf.range(4)[None, None],
                (pao_roles[None, ..., 0] > 0)
                | ~input_features.gather(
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
            **components,
            "pao_logits": pao_logits,
            "score_logits": score_logits,
            "score_probability": tf.nn.softmax(score_logits),
            "event_logits": event_logits,
            "deposit_logits": self.deposit(deposit)[..., 0],
        }

        immediate_raw = tf.gather(self.immediate_score(cells), shares, axis=1)
        # Reuse exact score/han/fu legality without sharing readouts.
        result["immediate_score_logits"] = tf.where(
            score_logits > -1e8, immediate_raw, -1e9
        )
        result["immediate_deposit_logits"] = self.immediate_deposit(deposit)[
            ..., 0
        ]
        result["immediate_pao_logits"] = tf.where(
            pao_logits > -1e8, self.immediate_pao(pao_hidden)[..., 0], -1e9
        )

        return result

    def joint_distributions(self, inputs):
        factors = self.distributions(inputs)
        merged = {**inputs, **factors}
        immediate = tf.ones(tf.shape(inputs["state"])[0], tf.bool)
        surviving = joint_settlement.conditional_factors(merged, ~immediate)
        ending = joint_settlement.conditional_factors(merged, immediate)
        ending["fixed_event_probability"] = factors["boundary_probability"][
            :, 1:
        ]
        survival_probability, _ = joint_settlement.probabilities(surviving)
        immediate_probability, _ = joint_settlement.probabilities(ending)
        decoded = {
            **joint_settlement.settlement_states(inputs),
            "joint_probability": immediate_probability
            + factors["boundary_probability"][:, :1, None]
            * survival_probability,
        }
        result = {**factors, **decoded}
        result["payment_probability"] = joint_settlement.marginals(result)
        return result

    def candidate_chunk(self, state, weights):
        """Direct Q from explicit weights, without settlement expansion."""
        with tf.keras.StatelessScope(
            state_mapping=zip(self.trainable_variables, weights)
        ):
            values = PaymentCritic.action_q(self, state)
        return values

    def chunk_statistics(self, inputs, labels, weights=None, diagnostics=True):
        # Inline the differentiable body into the chunk compilation. Nested
        # compiled gradients can specialize on forward tensor values.
        if weights is None:
            outputs = PaymentCritic.distributions(self, inputs)
        else:
            with tf.keras.StatelessScope(
                state_mapping=zip(self.trainable_variables, weights)
            ):
                outputs = PaymentCritic.distributions(self, inputs)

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
        supervised = {**inputs, **outputs}
        event = labels["boundary_event"]
        supervised = joint_settlement.conditional_factors(
            supervised, event > 0, event=event
        )
        metrics = joint_settlement.observed_terms(
            labels, supervised, mean=mean, support=support
        )
        metrics["q_mse"] = mean(
            (
                tf.square(outputs["action_q"] - labels["q_target"])
                if diagnostics
                else tf.zeros_like(labels["q_target"])
            ),
            labels["q_identified"],
        )
        metrics["conditional_payment_nll"] = metrics["payment_nll"]
        chosen_value = tf.gather(
            outputs["conditional_q"], event, axis=1, batch_dims=1
        )
        event_supported = tf.gather(
            outputs["boundary_legal"], event, axis=1, batch_dims=1
        )
        metrics["boundary_nll"] = mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=event, logits=outputs["boundary_logits"]
            ),
            event_supported,
        )
        # Diagnostics above and below stay comparable to realized J.
        target = labels["q_target"]
        if "q_adjustment" in labels:
            target += tf.where(event == 0, labels["q_adjustment"], 0.0)
        errors = tf.square(chosen_value - target)
        metrics["replay_fraction"] = mean(
            tf.cast(labels.get("replay", tf.zeros_like(errors)), tf.float32),
            labels["q_identified"],
        )
        if "paired" in labels:
            pair_loss = paired_errors(
                outputs["action_q"], {**labels, "q_target": target}
            )
            # Each pair contributes two half-errors and one unit of mass.
            metrics["paired_q_loss"] = mean(
                2.0 * pair_loss, labels["paired"] & labels["q_identified"]
            )
        else:
            metrics["paired_q_loss"] = tf.zeros(2, tf.float32)
        metrics["conditional_q_mse"] = mean(
            errors,
            labels["q_identified"],
        )
        if diagnostics:
            metrics["survival_q_mse"] = mean(
                tf.square(chosen_value - labels["q_target"]),
                labels["q_identified"] & (event == 0),
            )
            metrics["immediate_q_mse"] = mean(
                tf.square(chosen_value - labels["q_target"]),
                labels["q_identified"] & (event > 0),
            )
            metrics["boundary_brier"] = mean(
                tf.reduce_sum(
                    tf.square(
                        outputs["boundary_probability"]
                        - tf.one_hot(event, len(joint_settlement.EVENTS) + 1)
                    ),
                    axis=-1,
                ),
                labels["q_identified"],
            )
        else:
            for name in (
                "survival_q_mse",
                "immediate_q_mse",
                "boundary_brier",
            ):
                metrics[name] = tf.zeros(2)
        # Joint observed boundary and conditional settlement likelihood.
        metrics["payment_nll"] = (
            metrics["conditional_payment_nll"][0] + metrics["boundary_nll"][0],
            metrics["conditional_payment_nll"][1],
        )
        metrics["q_target_coverage"] = mean(
            tf.cast(labels["q_identified"], tf.float32),
            tf.ones_like(labels["q_identified"]),
        )
        return tf.stack([metrics[name] for name in CRITIC_METRICS])

    def chunk_gradients(
        self,
        inputs,
        labels,
        weights,
        upstream,
        gradients,
        gradient_metrics=None,
        return_statistics=False,
        diagnostics=True,
    ):
        """Compile statistics, differentiation and accumulation together."""
        with tf.GradientTape() as tape:
            tape.watch([inputs["state"], *weights])
            statistics = PaymentCritic.chunk_statistics(
                self, inputs, labels, weights, diagnostics=diagnostics
            )
            differentiated = statistics
            if gradient_metrics is not None:
                indices = [
                    CRITIC_METRICS.index(name) for name in gradient_metrics
                ]
                differentiated = tf.gather(statistics, indices)
                upstream = tf.gather(upstream, indices)
        values = tape.gradient(
            differentiated,
            [inputs["state"], *weights],
            output_gradients=upstream,
        )
        result = (
            values[0],
            [total + value for total, value in zip(gradients, values[1:])],
        )
        return (statistics, *result) if return_statistics else result

    def supervised_statistics(
        self,
        inputs,
        labels,
        valid=None,
        *,
        gradient_metrics=None,
        gradient_weights=None,
        diagnostics=True,
    ):
        """Fixed-weight objectives can retain gradients instead of replaying."""
        labels = {
            **labels,
            "valid": (
                tf.ones(tf.shape(inputs["state"])[0])
                if valid is None
                else tf.cast(valid, tf.float32)
            ),
        }

        if "boundary_event" not in labels:
            raise ValueError("Split Q requires exact boundary_event labels")
        tf.debugging.assert_greater_equal(labels["boundary_event"], 0)
        tf.debugging.assert_less_equal(
            labels["boundary_event"], len(joint_settlement.EVENTS)
        )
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

        # Keep settlement activations local to each chunk. Fixed-weight
        # imitation retains gradients; generic callers recompute backward.
        # Explicit weight tensors preserve the local replica's dependency;
        # implicit custom-gradient variable capture can select replica zero.
        @tf.custom_gradient
        def summarize(state, *weights):
            statistics = tf.zeros((len(CRITIC_METRICS), 2))
            saved_states = tf.TensorArray(tf.float32, size=0, dynamic_size=True)
            saved_weights = [tf.zeros_like(value) for value in weights]
            if gradient_weights is not None:
                fixed_upstream = tf.constant(
                    [
                        [gradient_weights.get(name, 0.0), 0.0]
                        for name in CRITIC_METRICS
                    ],
                    tf.float32,
                )
            for begin in tf.range(0, tf.shape(state)[0], STATISTICS_CHUNK):
                tf.autograph.experimental.set_loop_options(
                    parallel_iterations=1
                )
                chunk_inputs = {
                    **{
                        name: value[begin : begin + STATISTICS_CHUNK]
                        for name, value in inputs.items()
                    },
                    "state": state[begin : begin + STATISTICS_CHUNK],
                }
                chunk_labels = {
                    name: value[begin : begin + STATISTICS_CHUNK]
                    for name, value in labels.items()
                }
                if gradient_weights is None:
                    statistics += self.chunk_statistics(
                        chunk_inputs,
                        chunk_labels,
                        weights,
                        diagnostics=diagnostics,
                    )
                else:
                    chunk, state_gradient, saved_weights = self.chunk_gradients(
                        inputs=chunk_inputs,
                        labels=chunk_labels,
                        weights=weights,
                        upstream=fixed_upstream,
                        gradients=saved_weights,
                        gradient_metrics=tuple(gradient_weights),
                        return_statistics=True,
                        diagnostics=diagnostics,
                    )
                    statistics += chunk
                    saved_states = saved_states.write(
                        begin // STATISTICS_CHUNK, state_gradient
                    )

            @tf.function
            def backward(upstream):
                if gradient_weights is not None:
                    # Both supervised objectives cover every valid row. Their
                    # global mean therefore contributes one common scale.
                    first = CRITIC_METRICS.index(next(iter(gradient_weights)))
                    scale = upstream[first, 0] / fixed_upstream[first, 0]
                    tf.debugging.assert_near(
                        upstream[:, 0],
                        fixed_upstream[:, 0] * scale,
                        rtol=1e-5,
                        atol=1e-9,
                        message=(
                            "Cached critic gradient needs the fixed objective "
                            "weights and a shared denominator"
                        ),
                    )
                    return (
                        saved_states.concat() * scale,
                        *[value * scale for value in saved_weights],
                    )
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
                        gradient_metrics=gradient_metrics,
                        diagnostics=diagnostics,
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
        tf.debugging.assert_equal(
            statistics[CRITIC_METRICS.index("boundary_nll"), 1],
            tf.reduce_sum(labels["valid"]),
            message="Impossible observed immediate boundary",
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
    "conditional_payment_nll",
    "boundary_nll",
    "conditional_q_mse",
    "survival_q_mse",
    "immediate_q_mse",
    "boundary_brier",
    "paired_q_loss",
    "replay_fraction",
)


def metrics_from_statistics(statistics):
    """Reduce globally before deriving RMSE in the original J units."""
    return metrics_from_means(losses.packed_means(statistics))


def metrics_from_means(means):
    metrics = dict(zip(CRITIC_METRICS, tf.unstack(means)))
    return {
        **metrics,
        "q_rmse": tf.sqrt(metrics["q_mse"]),
    }


def chosen_actions(features, labels):
    return tf.where(
        features["decision_phase"] == 4,
        tf.where(labels["win_decision_logits"] == 1, 260, 111),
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


def active_candidates(features, selected):
    phase = input_features.gather(features["decision_phase"], selected[:, 0])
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
                        input_features.gather(
                            features["trigger_tile_id"], selected[:, 0]
                        ),
                        tf.int32,
                    )
                )
            )
        )
        | ((phase == 2) & (action >= 260))
        | ((phase == 4) & ((action == 111) | (action == 260)))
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
    # WIN pass and accept use the existing tileless slots 111 and 260.
    return tf.where(
        (features["decision_phase"] == 4)[:, None],
        tf.nn.softmax(outputs["win_decision_logits"])[:, :1]
        * tf.one_hot(111, 295)
        + tf.nn.softmax(outputs["win_decision_logits"])[:, 1:]
        * tf.one_hot(260, 295),
        probability,
    )
