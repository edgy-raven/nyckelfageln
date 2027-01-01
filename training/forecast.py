"""Expected SARSA(1) controls for outcome indicators in sampled matches."""

import numpy as np
import tensorflow as tf

# Per acting seat: utility, event, routes, availability, joint yaku and score.
# The scan stores only sampled rows. Opponents share their own yaku traces.
EVENT = slice(1, 61)
ROUTE = slice(61, 64)
REACH = slice(64, 66)
YAKU = slice(66, 112)
SCORE = slice(112, 188)
WIDTH = 188
PACKED = WIDTH + 3 * 48


def action_gaps(outputs, probabilities, chosen, valid):
    """Center each action prediction on its own logged behavior policy."""
    selected = outputs["selected"]
    rows, action = tf.unstack(selected, axis=1)
    mu = tf.gather_nd(probabilities, selected)
    chosen_weight = tf.cast(action == tf.gather(chosen, rows), tf.float32)
    weight = tf.where(tf.gather(valid, rows), chosen_weight - mu, 0.0)
    boundary = outputs["boundary_probability"]
    events = (
        boundary[:, 1:]
        + boundary[:, :1] * outputs["survival_event_probability"]
    )
    route = tf.sigmoid(outputs["route_affinity_logits"])
    available = outputs["completion_available"]
    completion = outputs["candidate_completion"]
    score = tf.reshape(completion[:, -76:], [-1, 2, 38])
    yaku = tf.reshape(completion[:, :46], [-1, 2, 23])

    # Only a scorable witness contributes a yaku or score label.
    def joint(values):
        return tf.reshape(
            available[..., None] * values, [tf.shape(rows)[0], -1]
        )

    outcomes = tf.concat(
        [events, route, available, joint(yaku), joint(score)], axis=-1
    )
    return tf.math.unsorted_segment_sum(
        weight[:, None] * outcomes, rows, tf.shape(chosen)[0]
    )


def ready_after(features, chosen):
    """A cut to tenpai resolves this forecast before any later decision."""
    index = tf.range(tf.shape(chosen)[0])
    cut = tf.stack([index, chosen % 37], axis=1)
    ready = tf.gather_nd(features["discard_action_all_shanten"], cut) == 1
    call = tf.reshape(features["call_discard_shanten"], [-1, 148])
    child = tf.gather(
        call, tf.clip_by_value(chosen - 112, 0, 147), batch_dims=1
    )
    return ((chosen >= 0) & (chosen < 111) & ready) | (
        (chosen >= 112) & (chosen < 260) & (child == 1)
    )


def backward(chain, gaps, stops, result):
    """One rotation of a hand, in reverse event order. No cross-wall leakage."""
    total = np.zeros((4, WIDTH), np.float32)
    for _, actor, i in reversed(chain):
        # Current opponent tenpai is already known to the label generator.
        for offset in range(1, 4):
            seat = (actor + offset) % 4
            if stops[i, offset]:
                total[seat, 61:] = 0
            start = WIDTH + (offset - 1) * 48
            result[i, start : start + 48] = total[seat, 64:112]
        own = total[actor]
        if stops[i, 0]:
            own[61:] = 0
        # Action heads condition on the recorded choice. Board forecasts
        # precede it and therefore also integrate the current action.
        result[i, :66] = own[:66]
        own -= gaps[i]
        result[i, 66:WIDTH] = own[66:]
        # Board-level self availability uses the same inclusive score mass.


def unpack(trace):
    """Restore the relative seat order used by completion labels."""
    own_score = tf.reshape(trace[:, SCORE], [-1, 2, 38])
    other = tf.reshape(trace[:, WIDTH:], [-1, 3, 48])
    mass = tf.concat(
        [tf.reduce_sum(own_score, axis=-1)[:, None], other[:, :, :2]], axis=1
    )
    hit = tf.concat([trace[:, None, YAKU], other[:, :, 2:]], axis=1)
    return mass, tf.reshape(hit, [-1, 4, 2, 23]), own_score


def binary_cost(logits, target, adjustment):
    """Bound only the signed control at hard masks."""
    return tf.nn.sigmoid_cross_entropy_with_logits(
        labels=target, logits=logits
    ) - adjustment * tf.clip_by_value(logits, -12.0, 12.0)


def route_target(yaku):
    """Either scoring mode witnesses a route at the first recorded tenpai."""
    hit = tf.reduce_any(yaku[:, 0] > 0, axis=1)
    return tf.cast(
        tf.stack(
            [
                hit[:, 1],
                hit[:, 18] | hit[:, 21],
                hit[:, 10] | hit[:, 11] | hit[:, 19],
            ],
            axis=1,
        ),
        tf.float32,
    )


def completion_terms(labels, outputs, trace, mean):
    """Correct joint label mass before conditioning on witness availability."""
    mass, hit, score = unpack(trace)

    def conditional(cost, control, known):
        # Masking the adjustment by the observed outcome biases its mean.
        all_rows = tf.ones_like(known)
        return tf.math.divide_no_nan(
            mean(tf.where(known, cost, 0.0) + control, all_rows),
            mean(tf.cast(known, tf.float32), all_rows),
        )

    yaku = tf.cast(labels["round_completion_yaku"], tf.float32)
    logits = outputs["round_completion_yaku_logits"]
    bounded = tf.clip_by_value(logits, -12.0, 12.0)
    yaku_loss = conditional(
        tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.maximum(yaku, 0.0), logits=logits
        ),
        mass[..., None] * tf.nn.softplus(bounded) - hit * bounded,
        yaku >= 0,
    )
    classes = tf.cast(labels["round_completion_score"][:, 0], tf.int32)
    logits = outputs["round_completion_score_logits"][:, 0]
    score_loss = conditional(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=tf.maximum(classes, 0), logits=logits
        ),
        -tf.reduce_sum(
            score * tf.maximum(tf.nn.log_softmax(logits), -12.0), axis=-1
        ),
        classes >= 0,
    )
    return dict(
        completion_yaku_loss=yaku_loss, completion_score_loss=score_loss
    )
