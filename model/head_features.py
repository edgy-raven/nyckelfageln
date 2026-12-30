"""Shared tile embeddings and analysis for private prediction heads."""

import math

import tensorflow as tf

from model import actions, input_features, joint_settlement, outcomes


def candidate_evidence(inputs, selected):
    """Route each action to its shared tile embedding and action type."""
    # Accepted-call choices are scored on their child as ordinary discards.
    action = selected[:, 1]
    discard = action < 111
    kan = action >= 261
    tile = tf.where(discard, action % 37, tf.where(kan, action - 261, 37))
    base = tf.gather(list(range(34)) + [4, 13, 22, 34], tile)
    meld_tiles = tf.cast(
        input_features.gather(inputs["meld_tiles"][:, 0, :, 0], selected[:, 0]),
        tf.int32,
    )
    meld_base = tf.where(meld_tiles < 34, meld_tiles, 4 + 9 * (meld_tiles - 34))
    added_kan = kan & tf.reduce_any(
        (input_features.gather(inputs["meld_type"][:, 0], selected[:, 0]) == 2)
        & (meld_base == base[:, None]),
        axis=-1,
    )
    return tf.concat(
        [
            input_features.tile_features(
                tile,
                input_features.gather(inputs["tile_embedding"], selected[:, 0]),
            ),
            tf.cast(
                tf.stack(
                    [
                        action < 37,
                        (action >= 37) & (action < 74),
                        (action >= 74) & (action < 111),
                        action == 111,
                        action == 260,
                        kan & ~added_kan,
                        added_kan,
                    ],
                    axis=-1,
                ),
                tf.float32,
            ),
        ],
        axis=-1,
    )


# Ordered attainable basic-point classes, including stacked yakuman.
REVERSAL_BASE_POINTS = sorted(
    {
        outcomes.basic_points(han, fu) if han else 8000 * fu
        for han, fu in outcomes.SCORE_STATES
    }
)


def placement_reversal(inputs):
    """Minimum value class for each winner/opponent/route, in relative seats.

    Routes are direct ron, third-party ron and tsumo. Zero means already
    ahead, 1..N index REVERSAL_BASE_POINTS, and N+1 means unreachable.
    """
    public = joint_settlement.public_inputs(inputs)
    scores = public["scores"]
    seats = tf.range(4)
    dealer = tf.cast(inputs["dealer_relative_seat"], tf.int32)
    priority = (seats[None] - public["first_dealer"][:, None]) % 4
    base = tf.constant(REVERSAL_BASE_POINTS, tf.float32)
    single = tf.math.ceil(base / 100) * 100
    double = tf.math.ceil(2 * base / 100) * 100
    ron = (
        tf.math.ceil(
            base[None, None]
            * tf.where(seats[None, :, None] == dealer[:, None, None], 6.0, 4.0)
            / 100
        )
        * 100
        + 300 * public["honba"][:, None, None]
    )
    tsumo_pay = (
        tf.where(
            (seats[None, :, None, None] == dealer[:, None, None, None])
            | (seats[None, None, :, None] == dealer[:, None, None, None]),
            double[None, None, None],
            single[None, None, None],
        )
        + 100 * public["honba"][:, None, None, None]
    )
    tsumo_pay = tf.where(
        tf.eye(4, dtype=tf.bool)[None, :, :, None], 0.0, tsumo_pay
    )
    gains = (
        tf.stack(
            [
                tf.broadcast_to(2 * ron[:, :, None], tf.shape(tsumo_pay)),
                tf.broadcast_to(ron[:, :, None], tf.shape(tsumo_pay)),
                tf.reduce_sum(tsumo_pay, axis=2)[:, :, None] + tsumo_pay,
            ],
            axis=3,
        )
        + public["pot"][:, None, None, None, None]
    )
    gap = scores[:, :, None] - scores[:, None, :]
    tie = priority[:, :, None] < priority[:, None, :]
    after = gap[..., None, None] + gains
    succeeds = (after > 0) | ((after == 0) & tie[..., None, None])
    n = len(REVERSAL_BASE_POINTS)
    threshold = tf.reduce_min(
        tf.where(succeeds, tf.range(1, n + 1), n + 1), axis=-1
    )
    threshold = tf.where(
        ((gap > 0) | ((gap == 0) & tie))[..., None], 0, threshold
    )
    opponents = (seats[:, None] + tf.range(1, 4)[None]) % 4
    return tf.stack(
        [
            tf.gather(threshold[:, seat], opponents[seat], axis=1)
            for seat in range(4)
        ],
        axis=1,
    )


def observed(inputs):
    """State-level analysis, without a learned projection or hidden labels."""
    fields = [
        tf.math.asinh(tf.cast(inputs[name], tf.float32))
        for name in (
            "known_unavailable_counts",
            "opponent_discard_count",
            "opponent_called_tile_count",
            "public_bonus",
        )
    ] + [
        tf.one_hot(tf.cast(inputs["riichi_state"], tf.int32), 3),
        tf.cast(inputs["ippatsu_alive"], tf.float32),
        tf.cast(inputs["open_opponent_yaku_possibility"], tf.float32),
        tf.reduce_sum(
            tf.one_hot(tf.cast(inputs["meld_type"], tf.int32), 6), axis=2
        ),
        tf.one_hot(tf.cast(inputs["dealer_relative_seat"], tf.int32), 4),
        tf.math.asinh(tf.cast(inputs["live_wall_count"], tf.float32))[:, None],
    ]
    for name in (
        "normal_self_shanten",
        "chiitoitsu_self_shanten",
        "kokushi_self_shanten",
        "self_efficiency",
        "closed_hand",
        "ranks",
        "dora_multiplicity",
        "public_visible_red_counts",
    ):
        fields.append(input_features.field_features(name, inputs[name]))
    fields.extend(
        [
            tf.cast(placement_reversal(inputs), tf.float32)
            / (len(REVERSAL_BASE_POINTS) + 1),
            tf.cast(
                inputs["candidate_hand_yaku_possibility"][:, 0], tf.float32
            ),
            tf.math.asinh(tf.cast(inputs["candidate_fu"][:, :1], tf.float32)),
        ]
    )
    return tf.concat(
        [
            tf.reshape(field, [-1, math.prod(field.shape[1:])])
            for field in fields
        ],
        axis=-1,
    )


def projected_draws(inputs, selected):
    """Ordinary draw counts and last drawer if this action takes effect."""
    remaining = tf.cast(
        input_features.gather(inputs["live_wall_count"], selected[:, 0]),
        tf.int32,
    ) - tf.cast(selected[:, 1] >= 261, tf.int32)
    source = tf.where(
        (input_features.gather(inputs["decision_phase"], selected[:, 0]) == 1)
        & (selected[:, 1] == 111),
        tf.cast(
            input_features.gather(inputs["trigger_source"], selected[:, 0]),
            tf.int32,
        ),
        0,
    )
    return tf.stack(
        [
            tf.cast(
                (
                    remaining[:, None]
                    + 3
                    - (tf.range(4)[None] - source[:, None] - 1) % 4
                )
                // 4,
                tf.float32,
            ),
            tf.one_hot((source + remaining) % 4, 4)
            * tf.cast(remaining > 0, tf.float32)[:, None],
        ],
        axis=-1,
    )


def last_draw_context(inputs, selected):
    """Current last-tile flags and projected seats without further calls.

    Seat projections describe ordinary live-wall draws, excluding rinshan.
    A kan consumes one live-wall tile for its replacement draw. A response
    pass continues after the discarder; our chii/pon continues after us.
    """
    wall = tf.cast(
        input_features.gather(inputs["live_wall_count"], selected[:, 0]),
        tf.int32,
    )
    response = (
        input_features.gather(inputs["decision_phase"], selected[:, 0]) == 1
    )
    source = tf.cast(
        input_features.gather(inputs["trigger_source"], selected[:, 0]),
        tf.int32,
    )
    return tf.concat(
        [
            tf.cast(
                tf.stack(
                    [
                        (wall == 0)
                        & (
                            input_features.gather(
                                inputs["current_draw_valid"], selected[:, 0]
                            )
                            > 0
                        )
                        & (
                            input_features.gather(
                                inputs["rinshan_state"], selected[:, 0]
                            )
                            == 0
                        ),
                        (wall == 0) & response,
                    ],
                    axis=-1,
                ),
                tf.float32,
            ),
            tf.one_hot((tf.where(response, source, 0) + wall) % 4, 4)
            * tf.cast(wall > 0, tf.float32)[:, None],
            projected_draws(inputs, selected)[..., 1],
        ],
        axis=-1,
    )


def candidate(inputs, selected):
    """Action-local analysis aligned to ordinary and accepted-call states."""
    hands = tf.stack(
        [
            selected[:, 0],
            tf.cast(
                input_features.gather(
                    actions.candidate_hand_indices(inputs), selected, nd=True
                ),
                tf.int32,
            ),
        ],
        axis=-1,
    )
    retained = []
    retained = [
        tf.einsum(
            "nt,ntd->nd",
            tf.cast(
                input_features.gather(
                    inputs["candidate_hand_counts"], hands, nd=True
                ),
                tf.float32,
            ),
            input_features.gather(inputs["tile_embedding"], selected[:, 0]),
        )
    ]
    values = [
        candidate_evidence(inputs, selected),
        last_draw_context(inputs, selected),
    ]
    for name in (
        "candidate_hand_yaku_possibility",
        "candidate_yaku_shanten",
        "candidate_fu",
    ):
        field = input_features.gather(inputs[name], hands, nd=True)
        values.append(
            tf.reshape(
                tf.math.asinh(tf.cast(field, tf.float32)),
                [-1, math.prod(field.shape[1:])],
            )
        )
    # Global IDs: discard 0:37, dama/riichi 37:111, pass 111,
    # skip-kan 260 and tile-specific kan 261:295. Calls use child discards.
    scoring = tf.stack(
        [
            selected[:, 0],
            tf.where(
                selected[:, 1] < 37,
                selected[:, 1],
                tf.where(
                    selected[:, 1] < 112,
                    selected[:, 1] - 37,
                    selected[:, 1] - 185,
                ),
            ),
        ],
        axis=-1,
    )
    for name in (
        "action_win_value_range",
        "action_win_value_valid",
        "action_value_eligible",
        "action_open_yaku_restricted",
    ):
        field = input_features.gather(inputs[name], scoring, nd=True)
        values.append(
            tf.reshape(
                tf.math.asinh(tf.cast(field, tf.float32)),
                [-1, math.prod(field.shape[1:])],
            )
        )
    cuts = tf.stack(
        [
            selected[:, 0],
            tf.where(selected[:, 1] < 111, selected[:, 1] % 37, 37),
        ],
        axis=-1,
    )
    for name in (
        "discard_action_normal_shanten",
        "discard_action_normal_ukeire_count",
        "discard_action_all_shanten",
        "discard_action_all_ukeire_count",
    ):
        values.append(
            input_features.gather(
                tf.pad(
                    tf.math.asinh(tf.cast(inputs[name], tf.float32)),
                    [[0, 0], [0, 1]],
                ),
                cuts,
                nd=True,
            )[:, None]
        )
    values.append(
        input_features.gather(
            tf.pad(inputs["kan_efficiency"], [[0, 0], [0, 1], [0, 0]]),
            tf.stack(
                [
                    selected[:, 0],
                    tf.where(selected[:, 1] >= 261, selected[:, 1] - 261, 34),
                ],
                axis=-1,
            ),
            nd=True,
        )
    )
    values.append(
        input_features.gather(
            tf.pad(
                tf.concat(
                    [
                        inputs["discard_abort"][:, 0],
                        tf.reshape(inputs["discard_abort"], [-1, 74]),
                    ],
                    axis=1,
                ),
                [[0, 0], [0, 1]],
            ),
            tf.stack(
                [selected[:, 0], tf.minimum(selected[:, 1], 111)], axis=-1
            ),
            nd=True,
        )[:, None]
    )
    return tf.concat(
        [tf.cast(value, tf.float32) for value in [*values, *retained]], axis=-1
    )


@tf.keras.utils.register_keras_serializable(package="nejimakidori")
class Observed(tf.keras.layers.Layer):
    def call(self, inputs):
        return observed(inputs)


@tf.keras.utils.register_keras_serializable(package="nejimakidori")
class Candidate(tf.keras.layers.Layer):
    def call(self, values):
        return candidate(*values)
