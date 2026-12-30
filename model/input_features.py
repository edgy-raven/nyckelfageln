"""Lossless semantic expansion of compact model inputs."""

import tensorflow as tf

TILE_WIDTH = 32


def gather(values, indices, *, nd=False, **kwargs):
    """Keep compact integer gathers on device without changing their values."""
    values = tf.convert_to_tensor(values)
    operation = tf.gather_nd if nd else tf.gather
    if values.dtype in (tf.int8, tf.uint8, tf.int16, tf.uint16):
        return tf.cast(
            operation(tf.cast(values, tf.float32), indices, **kwargs),
            values.dtype,
        )
    return operation(values, indices, **kwargs)


def candidate_melds(inputs):
    groups = tf.reduce_sum(
        tf.one_hot(tf.cast(inputs["candidate_meld_tiles"], tf.int32), 34)[
            ..., None
        ]
        * tf.one_hot(tf.cast(inputs["candidate_meld_types"], tf.int32), 5)[
            ..., None, :
        ],
        axis=-3,
    )
    red = tf.linalg.matmul(
        tf.cast(inputs["candidate_meld_red"], tf.float32),
        tf.one_hot([4, 13, 22], 34),
    )
    return tf.cast(tf.concat([groups, red[..., None]], -1), tf.int8)


def meld_tile_ids(inputs):
    codes = tf.cast(inputs["meld_tiles"], tf.int32)
    return tf.cast(
        tf.where(
            codes < 37, tf.where(codes < 34, codes, 4 + 9 * (codes - 34)), 0
        ),
        tf.int8,
    )


def meld_tile_red(inputs):
    return tf.cast(
        (inputs["meld_tiles"] >= 34) & (inputs["meld_tiles"] < 37), tf.int8
    )


def meld_tile_valid(inputs):
    return tf.cast(inputs["meld_tiles"] < 37, tf.int8)


def neural_features(inputs):
    return {
        **inputs,
        "candidate_melds": candidate_melds(inputs),
        "meld_tile_ids": meld_tile_ids(inputs),
        "meld_tile_red": meld_tile_red(inputs),
        "meld_tile_valid": meld_tile_valid(inputs),
    }


@tf.keras.utils.register_keras_serializable(package="nejimakidori")
class NeuralFeatures(tf.keras.layers.Layer):
    """Learn one shared tile representation from identity and public state."""

    def __init__(self, **kwargs):
        super().__init__(**{**kwargs, "autocast": False})
        self.tile_projection = tf.keras.layers.Dense(
            TILE_WIDTH,
            activation="gelu",
            dtype="float32",
            name="tile_projection",
        )

    def build(self, input_shape):
        self.tile_projection.build((None, 34, 42))
        super().build(input_shape)

    def call(self, inputs):
        result = {
            **neural_features(inputs),
            "tile_embedding": self.tile_projection(
                tf.concat(
                    [
                        tf.broadcast_to(
                            tf.eye(34)[None],
                            [tf.shape(inputs["dora_multiplicity"])[0], 34, 34],
                        ),
                        tf.cast(inputs["dora_multiplicity"] > 0, tf.float32)[
                            ..., None
                        ],
                        genbutsu_flags(inputs),
                        (
                            4
                            - tf.cast(
                                inputs["known_unavailable_counts"], tf.float32
                            )
                        )[..., None]
                        / 4,
                    ],
                    axis=-1,
                )
            ),
        }

        return result


def genbutsu_flags(inputs):
    """Three permanent and three until-hand-change flags, by base tile.

    Native pass history expires on tedashi, a call or a kan upgrade, not on
    draws/tsumogiri. Permanent safety takes precedence over temporary safety.
    These observed flags are features, not an extra hard ron mask.
    """
    permanent = inputs["genbutsu_to_seat"][:, 1:] > 0
    temporary = (inputs["passed_unchanged_to_seat"][:, 1:] > 0) & ~permanent
    return tf.cast(
        tf.transpose(tf.concat([permanent, temporary], axis=1), [0, 2, 1]),
        tf.float32,
    )


def tile_features(codes, embedding):
    """Gather shared vectors; red fives share rows, absent tiles use zero."""
    codes = tf.cast(codes, tf.int32)
    base = tf.where(codes < 34, codes, 4 + 9 * (codes - 34))
    base = tf.where(codes < 37, base, 34)
    return tf.gather(
        tf.pad(embedding, [[0, 0], [0, 1], [0, 0]]), base, batch_dims=1
    )


def field_features(name, value):
    """Scale public observations used by the private prediction heads."""
    value = tf.keras.ops.cast(value, "float32")[..., None]
    if name == "scores":
        return value / 100000
    if name == "ranks":
        return value / 4
    if name in ("closed_hand", "self_efficiency"):
        return value
    return tf.keras.ops.arcsinh(value)
