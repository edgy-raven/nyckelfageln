"""Public support at the resolution of one attempted policy action.

Class zero continues the hand. Remaining classes use the settlement event
order, including joint ron claims. These masks never constrain later events
inside the continuation branch.
"""

import tensorflow as tf

from model import actions, joint_settlement

WIDTH = 1 + len(joint_settlement.EVENTS)


def pending_deposits(features, selected):
    pending = tf.gather(features["riichi_state"], selected[:, 0]) == 1
    declaration = (
        (tf.gather(features["decision_phase"], selected[:, 0]) == 3)
        & (selected[:, 1] >= 74)
        & (selected[:, 1] < 111)
    )
    return pending | (declaration[:, None] & (tf.range(4)[None] == 0))


def resolved_deposits(features, selected):
    """Pending sticks accepted before a surviving cut/reaction resolves."""
    phase = tf.gather(features["decision_phase"], selected[:, 0])
    reaction = (phase == 1) | (
        (phase == 4) & (tf.gather(features["win_kind"], selected[:, 0]) == 1)
    )
    resolves = actions.discard_decisions(features, selected) | reaction
    return pending_deposits(features, selected) & resolves[:, None]


def immediate_deposit_legal(features, selected):
    """Only currently pending sticks can move at an immediate ending.

    Ron preempts its payer's pending stick. The merged abort event admits both
    accepted deposits and a triple-ron preemption; observed bank transfers still
    identify the actual outcome in supervision.
    """
    pending = pending_deposits(features, selected)
    events = tf.constant(joint_settlement.EVENTS)
    ron_payer = (events[:, 0, None] == 0) & (
        events[:, 1, None] == tf.range(4)[None]
    )
    required = pending[:, None] & ~ron_payer[None]
    deposits = tf.cast(tf.constant(joint_settlement.DEPOSITS), tf.bool)
    legal = tf.reduce_all(deposits[None, None] == required[:, :, None], axis=-1)
    rows, action = selected[:, 0], selected[:, 1]
    phase = tf.gather(features["decision_phase"], rows)
    own_cut = ((phase == 0) & (action < 37)) | (
        (phase == 3) & (action >= 37) & (action < 111)
    )
    ron_accept = (
        (phase == 4)
        & (action == 260)
        & (tf.gather(features["win_kind"], rows) == 1)
    )
    source = tf.where(
        own_cut,
        0,
        tf.cast(tf.gather(features["trigger_source"], rows), tf.int32),
    )
    tile = tf.where(
        own_cut,
        tf.gather(tf.constant(list(range(34)) + [4, 13, 22]), action % 37),
        tf.minimum(
            tf.cast(tf.gather(features["trigger_tile_id"], rows), tf.int32),
            33,
        ),
    )
    safe = tf.gather(actions.guaranteed_safe_tiles(features), rows)
    safe = tf.gather(safe, tile, axis=2, batch_dims=1)
    safe = tf.concat([tf.zeros_like(safe[:, :1]), safe], -1)
    triple = (own_cut | ron_accept) & ~tf.reduce_any(
        safe & (tf.range(4)[None] != source[:, None]), axis=-1
    )
    # Only a triple ron on a pending declaration's own tile can preempt
    # that stick; a later accepted call's cut cannot undo the acceptance.
    preempted = pending[:, None] & ~tf.eye(4, dtype=tf.bool)[None]
    abort_preemption = (
        tf.reduce_any(
            tf.reduce_all(
                deposits[None, None] == preempted[:, :, None], axis=-1
            )
            & (tf.range(4)[None] == source[:, None])[:, :, None],
            axis=1,
        )
        & triple[:, None]
    )
    return legal | (
        (events[:, 0] == 3)[None, :, None] & abort_preemption[:, None]
    )


def legal(features, selected):
    """Mask immediate events using only decision-time public information."""
    rows, action = selected[:, 0], selected[:, 1]
    phase = tf.gather(features["decision_phase"], rows)
    win_kind = tf.gather(features["win_kind"], rows)
    response = phase == 1
    win = phase == 4
    accept = win & (action == 260)
    reaction = response | (win & (win_kind == 1))
    direct_cut = ((phase == 0) & (action < 37)) | (
        (phase == 3) & (action >= 37) & (action < 111)
    )
    call_cut = response & (action >= 112) & (action < 260)
    own_kan = (phase == 2) & (action >= 261)
    cut = direct_cut | call_cut
    tile = tf.where(
        call_cut,
        tf.math.floormod(action - 112, 37),
        tf.where(own_kan, action - 261, tf.math.floormod(action, 37)),
    )
    tile = tf.minimum(tile, 36)
    base = tf.gather(tf.constant(list(range(34)) + [4, 13, 22]), tile)
    safe = tf.gather(actions.guaranteed_safe_tiles(features), rows)
    own_safe = tf.gather(safe, base, axis=2, batch_dims=1)
    own_safe = tf.concat([tf.ones_like(own_safe[:, :1]), own_safe], -1)
    trigger_tile = tf.cast(
        tf.gather(features["trigger_tile_id"], rows), tf.int32
    )
    trigger_tile = tf.minimum(trigger_tile, 33)
    trigger_safe = tf.gather(safe, trigger_tile, axis=2, batch_dims=1)
    trigger_safe = tf.concat([~accept[:, None], trigger_safe], axis=-1)
    source = tf.cast(tf.gather(features["trigger_source"], rows), tf.int32)
    events = tf.constant(joint_settlement.EVENTS)
    kind, payer, bits, draw = tf.unstack(events, axis=1)
    winners = (
        tf.bitwise.bitwise_and(
            bits[:, None], tf.bitwise.left_shift(1, tf.range(4))[None]
        )
        > 0
    )
    own_ron = (
        (cut | own_kan)[:, None]
        & (kind == 0)[None]
        & (payer == 0)[None]
        & ~tf.reduce_any(winners[None] & own_safe[:, None], axis=-1)
    )
    trigger_ron = (
        reaction[:, None]
        & (kind == 0)[None]
        & (payer[None] == source[:, None])
        & ~tf.reduce_any(winners[None] & trigger_safe[:, None], axis=-1)
        & (~accept[:, None] | winners[None, :, 0])
    )
    tsumo = (
        (accept & (win_kind == 2))[:, None]
        & (kind == 1)[None]
        & (payer == 0)[None]
    )
    declaration = (phase == 3) & (action >= 74) & (action < 111)
    forced_abort = direct_cut & (
        tf.gather_nd(
            features["discard_abort"],
            tf.stack([rows, tf.cast(declaration, tf.int32), tile], axis=1),
        )
        > 0
    )
    riichi = tf.gather(features["riichi_state"], rows) > 0
    melds = tf.gather(features["meld_type"], rows)
    kans = tf.reduce_sum(tf.cast(melds >= 3, tf.int32), axis=-1)
    four_kan = (tf.reduce_sum(kans, -1) >= 4) & (
        tf.reduce_sum(tf.cast(kans > 0, tf.int32), -1) > 1
    )
    first_cuts = tf.reduce_all(
        tf.gather(features["opponent_discard_count"], rows) <= 1, axis=-1
    ) & ~tf.reduce_any(melds > 0, axis=(1, 2))
    # A reaction view does not retain the previous actor's discard_abort
    # tensor. These public prerequisites conservatively retain wind aborts.
    trigger_abort = reaction & (
        tf.reduce_all(riichi, -1)
        | four_kan
        | (first_cuts & (trigger_tile >= 27) & (trigger_tile < 31))
    )
    own_triple = (cut | own_kan) & ~tf.reduce_any(own_safe[:, 1:], -1)
    other_trigger = tf.range(4)[None] != source[:, None]
    trigger_triple = (
        reaction & accept & ~tf.reduce_any(trigger_safe & other_trigger, -1)
    )
    abort = (forced_abort | trigger_abort | own_triple | trigger_triple)[
        :, None
    ] & (kind == 3)[None]
    last = tf.gather(features["live_wall_count"], rows) == 0
    draw_possible = last & (cut | (reaction & ~accept)) & ~forced_abort
    own_ready = (
        tf.gather_nd(
            features["discard_action_all_shanten"], tf.stack([rows, tile], -1)
        )
        == 1
    )
    call_ready = (
        tf.gather_nd(
            features["call_discard_shanten"],
            tf.stack(
                [rows, tf.clip_by_value((action - 112) // 37, 0, 3), tile], -1
            ),
        )
        == 1
    )
    standing_ready = tf.reduce_any(
        tf.stack(
            [
                tf.gather(features[name], rows) == 1
                for name in (
                    "normal_self_shanten",
                    "chiitoitsu_self_shanten",
                    "kokushi_self_shanten",
                )
            ],
            axis=-1,
        ),
        axis=-1,
    )
    ready = tf.where(
        cut, tf.where(call_cut, call_ready, own_ready), standing_ready
    ) | (win & (win_kind == 1))
    draw_ready = (
        tf.bitwise.bitwise_and(
            draw[:, None], tf.bitwise.left_shift(1, tf.range(4))[None]
        )
        > 0
    )
    exhaustive = (
        draw_possible[:, None]
        & (kind == 2)[None]
        & (draw_ready[None, :, 0] == ready[:, None])
        & tf.reduce_all(draw_ready[None] | ~riichi[:, None], -1)
    )
    nagashi = tf.gather(features["nagashi_possible"], rows) > 0
    terminal_tile = (base >= 27) | (base % 9 == 0) | (base % 9 == 8)
    nagashi &= ~(
        tf.one_hot(0, 4, on_value=True, off_value=False)[None]
        & (call_cut | (cut & ~terminal_tile))[:, None]
    )
    nagashi &= ~((tf.range(4)[None] == source[:, None]) & call_cut[:, None])
    nagashi_ending = (
        draw_possible[:, None]
        & (kind == 4)[None]
        & tf.reduce_all(~winners[None] | nagashi[:, None], -1)
    )
    # Public declarations rule out every follow-up call on a last discard.
    # Otherwise a call can move the boundary to its next decision.
    no_call = tf.reduce_all(riichi[:, 1:], -1)
    survives = ~(accept | forced_abort | (direct_cut & last & no_call))
    return tf.concat(
        [
            survives[:, None],
            own_ron | trigger_ron | tsumo | abort | exhaustive | nagashi_ending,
        ],
        axis=-1,
    )
