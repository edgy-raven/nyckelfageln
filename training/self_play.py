"""Simulator inputs and fixed-policy game collection for benchmarks."""

import json

import numpy

from log_dataset import _native_collection, boundary_outcomes, call_states
from model import actions, outcomes


def initial_features(seed):
    """Valid model-build inputs from fresh simulator states, without records."""
    collector = _native_collection.NativeCollector(8, seed)
    request = collector.next()
    return call_states.from_request(request)


def predictor(actor):
    """Pack on the CPU and transfer a few lossless buffers per inference."""
    import tensorflow as tf

    from log_dataset import training_data

    packing = training_data.PackedBatch(
        {
            name: tf.TensorSpec([None, *spec["shape"]], spec["dtype"])
            for name, spec in call_states.BASE_INPUTS.items()
        }
    )

    def infer(inputs):
        outputs = actor(
            call_states.unpack(inputs, packing), training=False, include_q=False
        )
        return tf.concat(
            [outputs[name] for name in actions.TRAIN_POLICY_HEADS],
            axis=1,
        )

    @tf.function(
        input_signature=[
            {
                "base": {
                    dtype: tf.TensorSpec(
                        [None, None],
                        (
                            "float32"
                            if dtype in ("bool", "int8", "int16", "int32")
                            else dtype
                        ),
                    )
                    for dtype in packing.groups
                },
                "post": {
                    dtype: tf.TensorSpec(
                        [None, None],
                        (
                            "float32"
                            if dtype in ("bool", "int8", "int16", "int32")
                            else dtype
                        ),
                    )
                    for dtype in packing.groups
                },
                "owner": tf.TensorSpec([None], "int32"),
                "option": tf.TensorSpec([None], "int32"),
            },
            tf.TensorSpec([], tf.int32),
        ]
    )
    def predict(inputs, count):
        outputs = infer(inputs)
        return outputs[:count]

    boundaries = numpy.cumsum(
        [actions.ACTOR_OUTPUTS[name][0] for name in actions.TRAIN_POLICY_HEADS]
    )[:-1]

    def packed_predict(inputs):
        count = len(inputs["decision_phase"])
        size = 1 << (count - 1).bit_length()
        indices = numpy.minimum(numpy.arange(size), count - 1)
        with tf.device("/CPU:0"):
            packed = tf.nest.map_structure(
                tf.convert_to_tensor,
                call_states.pack_numpy(
                    call_states.select(inputs, indices), packing
                ),
            )
            count = tf.constant(count, tf.int32)
        # Transfer one contiguous buffer; simulation consumes NumPy logits.
        return dict(
            zip(
                actions.TRAIN_POLICY_HEADS,
                numpy.split(predict(packed, count).numpy(), boundaries, axis=1),
            )
        )

    return packed_predict


def policy_log_probabilities(outputs, heads, legal):
    """Normalize active policy heads over their exact legal action masks."""
    scores = numpy.full((len(heads), 150), -1e9, numpy.float32)
    for head, name in enumerate(actions.TRAIN_POLICY_HEADS):
        rows = heads == head
        scores[rows, : actions.ACTOR_OUTPUTS[name][0]] = numpy.asarray(
            outputs[name]
        )[rows]
    scores[~legal] = -1e9
    scores -= scores.max(axis=1, keepdims=True)
    log_probability = scores - numpy.log(
        numpy.exp(scores).sum(axis=1, keepdims=True)
    )
    log_probability[~legal] = -1e9
    return log_probability


def request_batch(request):
    """Decode one simulator request."""
    return {
        "features": call_states.from_request(request),
        "head": numpy.asarray(request["head"]),
        "legal": numpy.frombuffer(request["legal"], numpy.bool_).reshape(
            len(request["head"]), 150
        ),
        "indices": numpy.asarray(
            [request[name] for name in ("game", "hand", "seat", "event")]
        ).T,
    }


def boundary_events(logs, indices, features, chosen):
    """Label the actual resolution of each simulated action from its log."""
    phase = numpy.asarray(features["decision_phase"])
    action = numpy.select(
        [phase == 0, phase == 3, phase == 1, phase == 4],
        [
            chosen,
            chosen + 37,
            numpy.where(
                chosen == 149,
                261 + numpy.asarray(features["trigger_tile_id"], numpy.int32),
                chosen + 111,
            ),
            numpy.where(chosen == 0, 111, 260),
        ],
        default=chosen + 260,
    )
    starts = [
        [i for i, event in enumerate(events) if event["type"] == "start_kyoku"]
        + [len(events)]
        for events in logs
    ]
    hands = [
        [events[begin:end] for begin, end in zip(offsets, offsets[1:])]
        for events, offsets in zip(logs, starts)
    ]
    return numpy.asarray(
        [
            boundary_outcomes.resolve(
                hands[game][hand],
                actor=int(seat),
                start_index=int(event - starts[game][hand]),
                phase=int(phase[row]),
                action=int(action[row]),
                win_action=int(chosen[row]) if phase[row] == 4 else None,
            )
            for row, (game, hand, seat, event) in enumerate(indices)
        ],
        dtype=numpy.int32,
    )


def collect(predict, games, seed, *, with_labels=False):
    """Collect fresh own-policy games with exact observed outcomes."""
    collector = _native_collection.NativeCollector(games, seed)
    generator = numpy.random.default_rng(seed)
    batches = []
    simulated_decisions = 0
    while (request := collector.next()) is not None:
        count = len(request["head"])
        simulated_decisions += count
        batch = request_batch(request)
        outputs = predict(batch["features"])
        batch["behavior"] = policy_log_probabilities(
            outputs, batch["head"], batch["legal"]
        )
        cumulative = numpy.exp(batch["behavior"]).cumsum(
            axis=1, dtype=numpy.float64
        )
        cumulative /= cumulative[:, -1:]
        batch["chosen"] = (
            generator.random((len(cumulative), 1)) >= cumulative
        ).sum(axis=1)
        collector.submit(batch["chosen"].tolist())
        batches.append(batch)
    logs, statistics = collector.finish()
    statistics["simulated_decisions"] = simulated_decisions
    logs = [json.loads(events) for events in logs]
    for events in logs:
        outcomes.normalize_draw_payments(events)
    payments = []
    endings = []
    for events in logs:
        assert events[-1]["type"] in ("end_game", "start_kyoku")
        starts = [
            i
            for i, event in enumerate(events)
            if event["type"] == "start_kyoku"
        ]
        completed = len(starts) - (events[-1]["type"] != "end_game")
        hands = [
            events[start:end]
            for start, end in zip(
                starts[:completed], starts[1:] + [len(events)]
            )
        ]
        payments.append([outcomes.terminal_payments(hand) for hand in hands])
        endings.extend(outcomes.terminal_ending(hand) for hand in hands)
    indices = numpy.concatenate([batch.pop("indices") for batch in batches])
    hand_indices = (
        numpy.concatenate(
            ([0], numpy.cumsum([len(game) for game in payments]))
        )[indices[:, 0]]
        + indices[:, 1]
    )
    batch = {
        name: numpy.concatenate([batch[name] for batch in batches])
        for name in ("head", "legal", "chosen", "behavior")
    }
    features = call_states.concatenate([part["features"] for part in batches])
    if with_labels:
        from log_dataset import training_targets

        batch["labels"] = training_targets.label_rollouts(
            logs, indices, features
        )
    payment_kind, payer, recipient = numpy.nonzero(outcomes.PAYMENT_CELLS)
    batch["payment_points"] = numpy.concatenate(payments)[
        hand_indices[:, None],
        payment_kind,
        (indices[:, 2, None] + payer) % 4,
        (indices[:, 2, None] + recipient) % 4,
    ] + numpy.int32(1000) * (
        (payment_kind == 3) & (features["riichi_state"][:, recipient] == 2)
    )
    batch["ending_kind"] = numpy.asarray(
        [ending["round_end_kind"] for ending in endings], dtype=numpy.int8
    )[hand_indices]
    source = numpy.asarray(
        [ending["round_end_source"] for ending in endings], dtype=numpy.int8
    )[hand_indices]
    batch["ending_source"] = numpy.where(
        source >= 0, (source - indices[:, 2]) % 4, -1
    ).astype(numpy.int8)
    batch["ending_tenpai"] = numpy.stack(
        [ending["round_end_tenpai"] for ending in endings]
    )[
        hand_indices[:, None],
        (indices[:, 2, None] + numpy.arange(4)) % 4,
    ]
    batch["boundary_event"] = boundary_events(
        logs, indices, features, batch["chosen"]
    )
    batch["features"] = features
    return batch, statistics
