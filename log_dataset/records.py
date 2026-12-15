"""Single numeric TFRecord contract for training and inference."""

import hashlib
import json
import math
import pathlib

import numpy

from log_dataset import _native_collection, call_states

BELIEF_LABELS = (
    "opponent_shanten",
    "opponent_ukeire",
    "opponent_hand_counts",
    "round_completion_yaku",
    "round_completion_score",
    "candidate_yaku_affinity",
    "ron_legal",
)


REFERENCE_INPUTS = {
    name: {"shape": [5], "dtype": "int8"}
    for name in ("dora_tile_id", "dora_valid")
}

LABELS = {
    "ron_payments": {"shape": [3, 37], "dtype": "int32"},
    "ron_legal": {"shape": [3, 37], "dtype": "int8"},
    "win_action": {"shape": [], "dtype": "int8"},
    "candidate_yaku_affinity": {"shape": [16, 3], "dtype": "float16"},
    "opponent_shanten": {"shape": [3], "dtype": "int8"},
    "opponent_ukeire": {"shape": [3, 34], "dtype": "int8"},
    "opponent_hand_counts": {"shape": [3, 37], "dtype": "int8"},
    "terminal_payment": {"shape": [4, 4, 4], "dtype": "int32"},
    "round_end_kind": {"shape": [], "dtype": "int8"},
    "round_end_source": {"shape": [], "dtype": "int8"},
    "round_end_tenpai": {"shape": [4], "dtype": "int8"},
    "round_completion_yaku": {"shape": [4, 2, 23], "dtype": "int8"},
    "round_completion_score": {"shape": [4, 2], "dtype": "int16"},
    "discard_action": {"shape": [], "dtype": "int8"},
    "continuation_discard": {"shape": [], "dtype": "int8"},
    "riichi_action": {"shape": [], "dtype": "int8"},
    "response_action": {"shape": [], "dtype": "int8"},
    "chi_pattern": {"shape": [], "dtype": "int8"},
    "kan_action": {"shape": [], "dtype": "int8"},
}


PACKING = {
    "feature/rb1_riichi": (2, 0),
    "feature/river_pre_tsumogiri": (1, 0),
    "feature/river_pre_current_dora_multiplicity": (3, 0),
    "feature/river_pre_dora_multiplicity_at_discard": (3, 0),
    "feature/river_post_tsumogiri": (1, 0),
    "feature/river_post_current_dora_multiplicity": (3, 0),
    "feature/river_post_dora_multiplicity_at_discard": (3, 0),
    "feature/candidate_hand_yaku_possibility": (1, 0),
    "feature/open_opponent_yaku_possibility": (1, 0),
    "feature/opponent_called_tile_count": (5, 0),
    "feature/opponent_discard_count": (6, 0),
    "feature/nagashi_possible": (1, 0),
    "feature/pao_payer": (3, 1),
    "feature/riichi_push_count": (7, 0),
    "feature/genbutsu_to_seat": (1, 0),
    "feature/passed_unchanged_to_seat": (1, 0),
    "feature/sotogawa_earliest_turn_to_seat": (3, 0),
    "label/opponent_ukeire": (2, 1),
    "label/round_completion_yaku": (2, 1),
}

FIELDS = {
    prefix + "/" + name: definition
    for prefix, fields in (
        ("feature", _native_collection.INPUTS),
        ("label", LABELS),
    )
    for name, definition in fields.items()
}
FIELDS["feature/post_call"] = {"shape": [], "dtype": "string"}
FIELDS.update(
    {"reference/" + name: spec for name, spec in REFERENCE_INPUTS.items()}
)


COMPLETION_FIELD = "feature/completion_supports"
BOUNDARY_FIELD = "label/boundary_event"
COMPLETION_WIDTHS = {
    name: int(numpy.prod(spec["shape"]))
    for name, spec in call_states.COMPLETION_INPUTS.items()
}
COMPLETION_BYTES = (sum(COMPLETION_WIDTHS.values()) + 7) // 8


THREAT_FIELD = "feature/any_visible_threat"
RB1_FIELD = "feature/rb1_riichi"
RB1_VERSION_FIELD = "feature/rb1_version"
RB1_VERSION = 2
LEGACY_RB1 = b"legacy"


def parse_fields():
    import tensorflow as tf

    return {
        **{name: tf.io.FixedLenFeature([], tf.string) for name in FIELDS},
        RB1_FIELD: tf.io.FixedLenFeature(
            [], tf.string, default_value=LEGACY_RB1
        ),
        RB1_VERSION_FIELD: tf.io.FixedLenFeature([], tf.int64, default_value=0),
        THREAT_FIELD: tf.io.FixedLenFeature([], tf.int64, default_value=-1),
        COMPLETION_FIELD: tf.io.FixedLenFeature(
            [], tf.string, default_value=""
        ),
        BOUNDARY_FIELD: tf.io.FixedLenFeature([], tf.int64, default_value=-1),
    }


def encode_completion(features):
    features = call_states.with_completion(features)
    rows = 1 + len(features["post_call_owner"])
    flags = numpy.concatenate(
        [
            numpy.concatenate(
                [features[name][None], features["post_call_" + name]], axis=0
            ).reshape(rows, width)
            for name, width in COMPLETION_WIDTHS.items()
        ],
        axis=1,
    )
    return numpy.packbits(flags, axis=1, bitorder="little").tobytes()


def decode_completion(features, serialized):
    import tensorflow as tf

    counts = (
        tf.math.bincount(
            features["post_call_owner"],
            minlength=tf.shape(features["decision_phase"])[0],
        )
        + 1
    )

    def from_record():
        with tf.control_dependencies(
            [
                tf.debugging.assert_equal(
                    tf.strings.length(serialized, unit="BYTE"),
                    counts * COMPLETION_BYTES,
                    message="Completion support record width mismatch",
                )
            ]
        ):
            raw = tf.reshape(
                tf.io.decode_raw(tf.strings.reduce_join(serialized), tf.uint8),
                [-1, COMPLETION_BYTES],
            )
        bits = tf.not_equal(
            tf.bitwise.bitwise_and(
                raw[..., None],
                tf.constant([1, 2, 4, 8, 16, 32, 64, 128], tf.uint8),
            ),
            0,
        )
        bits = tf.reshape(bits, [-1, 8 * COMPLETION_BYTES])
        starts = tf.cumsum(counts, exclusive=True)
        base = tf.scatter_nd(
            starts[:, None], tf.ones_like(starts, tf.bool), [tf.shape(bits)[0]]
        )
        result = dict(features)
        offset = 0
        for name, width in COMPLETION_WIDTHS.items():
            shape = call_states.COMPLETION_INPUTS[name]["shape"]
            values = tf.reshape(bits[:, offset : offset + width], [-1, *shape])
            result[name] = tf.boolean_mask(values, base)
            result["post_call_" + name] = tf.boolean_mask(values, ~base)
            offset += width
        return result

    if serialized is None:
        return call_states.with_completion(features)
    return tf.cond(
        tf.reduce_all(tf.strings.length(serialized) > 0),
        from_record,
        lambda: call_states.with_completion(features),
    )


def game_partition(game_id):
    """Keep original games in the same corpus and rollout holdout bucket."""
    return int.from_bytes(hashlib.sha256(game_id.encode()).digest()[:4]) % 10


def encode(name, value):
    value = numpy.asarray(value, dtype=FIELDS[name]["dtype"])
    if name in PACKING:
        width, offset = PACKING[name]
        values = value.reshape(-1).astype(numpy.int64) + offset
        bits = ((values[:, None] >> numpy.arange(width)) & 1).reshape(-1)
        raw = numpy.packbits(
            bits.astype(numpy.uint8), bitorder="little"
        ).tobytes()
    else:
        raw = value.tobytes()
    return raw.rstrip(b"\0")


def serialize_observation(observation):
    import tensorflow as tf

    from log_dataset import focus_sampling

    example = tf.train.Example()
    example.features.feature[RB1_VERSION_FIELD].int64_list.value.append(
        RB1_VERSION
    )
    example.features.feature[THREAT_FIELD].int64_list.value.append(
        int(focus_sampling.any_visible_threat(observation.features))
    )
    if getattr(observation, "boundary_event", None) is not None:
        example.features.feature[BOUNDARY_FIELD].int64_list.value.append(
            int(observation.boundary_event)
        )
    for prefix, values, definitions in (
        ("feature", observation.features, _native_collection.INPUTS),
        ("label", vars(observation), LABELS),
    ):
        for name, definition in definitions.items():
            example.features.feature[
                prefix + "/" + name
            ].bytes_list.value.append(
                encode(
                    prefix + "/" + name,
                    numpy.asarray(
                        values[name], dtype=definition["dtype"]
                    ).reshape(definition["shape"]),
                )
            )
    example.features.feature["feature/post_call"].bytes_list.value.append(
        call_states.serialize(observation.features)
    )
    example.features.feature[COMPLETION_FIELD].bytes_list.value.append(
        encode_completion(observation.features)
    )
    for name, value in observation.reference_inputs.items():
        example.features.feature["reference/" + name].bytes_list.value.append(
            numpy.asarray(value, dtype="int8").tobytes()
        )
    for name in ("game_id", "kyoku_id"):
        example.features.feature["meta/" + name].bytes_list.value.append(
            getattr(observation, name).encode()
        )
    for name in ("decision_index", "actor"):
        example.features.feature["meta/" + name].int64_list.value.append(
            int(getattr(observation, name))
        )
    return example.SerializeToString()


def parse_batch(examples):
    import tensorflow as tf

    parsed = tf.io.parse_example(
        examples,
        parse_fields(),
    )
    return decode_batch(parsed)


def legacy_rb1(
    counts,
    reds,
    meld_tiles,
    meld_types,
    legal,
    unavailable,
    public_reds,
    indicators,
    indicator_valid,
    seat,
    wind,
    turns,
):
    """Reconstruct actor-visible values for legacy training rows."""
    result = numpy.zeros((len(legal), 37), dtype=numpy.int8)
    for row in range(len(legal)):
        tiles = []
        for base, count in enumerate(counts[row, 0]):
            first = int(base in (4, 13, 22) and not reds[row, 0, base // 9])
            tiles.extend(
                4 * base + copy for copy in range(first, first + count)
            )
        flags = _native_collection.legacy_prior(
            tiles=tiles,
            ankan=meld_tiles[row, 0, meld_types[row, 0] == 3].tolist(),
            legal=legal[row].tolist(),
            unavailable=unavailable[row].tolist(),
            unavailable_red=(public_reds[row] + reds[row, 0]).tolist(),
            dora=(4 * indicators[row, indicator_valid[row] > 0]).tolist(),
            winds=(int(seat[row, 0]), int(wind[row])),
            turns=int(turns[row, 0]),
        )
        result[row] = numpy.frombuffer(flags, dtype=numpy.int8)
    return result


def complete_rb1(inputs, indicators, indicator_valid, legacy):
    import tensorflow as tf

    flags = inputs["rb1_riichi"]
    existing = tf.where(legacy[:, None], tf.zeros_like(flags), flags)
    indices = tf.where(
        legacy
        & (inputs["decision_phase"] == 3)
        & tf.reduce_any(inputs["riichi_discard_legal_mask"] > 0, axis=1)
    )
    fields = (
        "candidate_hand_counts",
        "candidate_hand_red",
        "candidate_meld_tiles",
        "candidate_meld_types",
        "riichi_discard_legal_mask",
        "known_unavailable_counts",
        "public_visible_red_counts",
    )
    inputs_tail = ("seat_wind", "prevailing_wind", "opponent_discard_count")

    def fill():
        values = tf.numpy_function(
            legacy_rb1,
            [
                tf.gather(value, indices[:, 0])
                for value in (
                    *(inputs[name] for name in fields),
                    tf.cast(indicators, tf.int32),
                    indicator_valid,
                    *(inputs[name] for name in inputs_tail),
                )
            ],
            tf.int8,
        )
        return tf.tensor_scatter_nd_update(
            existing, indices, tf.ensure_shape(values, [None, 37])
        )

    return tf.cond(tf.size(indices) > 0, fill, lambda: existing)


def decode_batch(parsed):
    """Decode shared numeric fields from one parsed Example batch."""
    import tensorflow as tf

    decoded = {}
    for name, definition in FIELDS.items():
        if name == "feature/post_call":
            continue
        size = math.prod(definition["shape"])
        dtype = tf.as_dtype(definition["dtype"])
        if name in PACKING:
            width, offset = PACKING[name]
            bit = numpy.arange(size) * width
            raw = tf.io.decode_raw(
                parsed[name], tf.uint8, fixed_length=(size * width + 7) // 8
            )
            if 8 % width == 0:
                words = tf.gather(raw, bit // 8, axis=1)
            else:
                # Read at most two bytes per value, including crossings.
                raw = tf.pad(tf.cast(raw, tf.uint16), [[0, 0], [0, 1]])
                words = tf.bitwise.bitwise_or(
                    tf.gather(raw, bit // 8, axis=1),
                    tf.bitwise.left_shift(
                        tf.gather(raw, bit // 8 + 1, axis=1), 8
                    ),
                )
            values = (
                tf.cast(
                    tf.bitwise.bitwise_and(
                        tf.bitwise.right_shift(
                            words, tf.constant(bit % 8, words.dtype)
                        ),
                        (1 << width) - 1,
                    ),
                    tf.int32,
                )
                - offset
            )
            values = tf.cast(values, dtype)
        else:
            values = tf.io.decode_raw(
                parsed[name],
                tf.uint16 if dtype == tf.float16 else dtype,
                fixed_length=size * dtype.size,
            )
            if dtype == tf.float16:
                values = tf.bitcast(values, tf.float16)
        decoded[name] = tf.reshape(values, [-1, *definition["shape"]])
    inputs = {
        name: decoded["feature/" + name] for name in _native_collection.INPUTS
    }
    inputs["rb1_riichi"] = complete_rb1(
        inputs,
        decoded["reference/dora_tile_id"],
        decoded["reference/dora_valid"],
        (parsed[RB1_VERSION_FIELD] != RB1_VERSION)
        | tf.equal(parsed[RB1_FIELD], LEGACY_RB1),
    )
    inputs.update(call_states.decode(parsed["feature/post_call"]))
    inputs = decode_completion(inputs, parsed.get(COMPLETION_FIELD))
    labels = {name: decoded["label/" + name] for name in LABELS}
    labels["stored_visible_threat"] = tf.cast(
        parsed.get(
            THREAT_FIELD, tf.fill(tf.shape(inputs["decision_phase"]), -1)
        ),
        tf.int32,
    )
    labels["boundary_event"] = (
        tf.cast(parsed[BOUNDARY_FIELD], tf.int32)
        if BOUNDARY_FIELD in parsed
        else tf.fill(tf.shape(labels["win_action"]), -1)
    )
    labels["reference_inputs"] = {
        name: decoded["reference/" + name] for name in REFERENCE_INPUTS
    }
    labels.update(
        {
            "win_decision_logits": labels["win_action"],
            "discard_policy_logits": labels["discard_action"],
            "riichi_policy_logits": tf.where(
                labels["riichi_action"] >= 0,
                tf.cast(labels["riichi_action"], tf.int32) * 37
                + tf.cast(labels["continuation_discard"], tf.int32),
                -1,
            ),
            "response_policy_logits": tf.where(
                labels["response_action"] == 0,
                0,
                tf.where(
                    labels["response_action"] == 1,
                    1
                    + tf.cast(labels["chi_pattern"], tf.int32) * 37
                    + tf.cast(labels["continuation_discard"], tf.int32),
                    tf.where(
                        labels["response_action"] == 2,
                        112 + tf.cast(labels["continuation_discard"], tf.int32),
                        tf.where(labels["response_action"] == 3, 149, -1),
                    ),
                ),
            ),
            "kan_action_logits": labels["kan_action"],
        }
    )
    return inputs, labels


def compatible_input_schema(schema):
    current = _native_collection.INPUTS
    legacy = {
        name: spec for name, spec in current.items() if name != "rb1_riichi"
    }
    return schema in (current, legacy)


def validate_summary(data):
    summary = json.loads(
        (pathlib.Path(data) / "dataset_summary.json").read_text()
    )
    for name, expected in {
        "input_schema": _native_collection.INPUTS,
        "label_schema": LABELS,
        "reference_schema": REFERENCE_INPUTS,
    }.items():
        matches = (
            compatible_input_schema(summary.get(name))
            if name == "input_schema"
            else summary.get(name) == expected
        )
        if not matches:
            raise ValueError(f"dataset {name} requires regeneration")
