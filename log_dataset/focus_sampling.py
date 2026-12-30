"""Public focus conditions for human sampling and counterfactual roots."""

import numpy

from log_dataset import shanten


def visible_threat(features, seat):
    """Historical public threat rule for one relative opponent seat."""
    opened = (features["meld_type"][seat] > 0) & (
        features["meld_type"][seat] != 4
    )
    if (
        features["riichi_state"][seat] > 0
        or opened.sum() >= 3
        or (opened.sum() >= 2 and features["opponent_discard_count"][seat] >= 9)
    ):
        return True
    han = 0
    suits = set()
    for slot, kind in enumerate(features["meld_type"][seat]):
        if not kind:
            continue
        tiles = features["meld_tiles"][seat, slot]
        base = shanten.BASE_IDS[tiles[tiles < 37]]
        han += int(base[0] >= 31)
        han += int(base[0] == 27 + features["seat_wind"][seat])
        han += int(base[0] == 27 + features["prevailing_wind"])
        han += int(features["dora_multiplicity"][base].sum())
        han += int(((tiles >= 34) & (tiles < 37)).sum())
        if opened[slot]:
            suits.update(base[base < 27] // 9)
    if opened.sum() >= 2 and len(suits) == 1:
        middle_suits = set()
        for segment in ("pre", "post"):
            tiles = features[f"river_{segment}_tile_id"][seat - 1]
            middle_suits.update(
                tiles[
                    (features[f"river_{segment}_valid"][seat - 1] > 0)
                    & (tiles < 27)
                    & (tiles % 9 >= 2)
                    & (tiles % 9 <= 6)
                ]
                // 9
            )
        if len(middle_suits | suits) == 3:
            han += 2
    return han >= 3


def any_visible_threat(features):
    return any(visible_threat(features, seat) for seat in range(1, 4))


def any_visible_threat_batch(f):
    """Apply the scalar public threat rule to all rows and opponents at once."""
    kind = f["meld_type"][:, 1:]
    opened = (kind > 0) & (kind != 4)
    count = opened.sum(axis=-1)
    early = (
        (f["riichi_state"][:, 1:] > 0)
        | (count >= 3)
        | ((count >= 2) & (f["opponent_discard_count"][:, 1:] >= 9))
    )
    tiles = f["meld_tiles"][:, 1:]
    valid = tiles < 37
    base = shanten.BASE_IDS[numpy.minimum(tiles, 36)]
    first = numpy.take_along_axis(
        base, valid.argmax(axis=-1)[..., None], axis=-1
    )[..., 0]
    active = kind != 0
    han = (
        (first >= 31).astype(numpy.int32)
        + (first == 27 + f["seat_wind"][:, 1:, None])
        + (first == 27 + f["prevailing_wind"][:, None, None])
    )
    dora = f["dora_multiplicity"][
        numpy.arange(len(kind))[:, None, None, None], base
    ]
    han += (dora * valid).sum(axis=-1)
    han += ((tiles >= 34) & valid).sum(axis=-1)
    han = (han * active).sum(axis=-1)
    suits = numpy.zeros((*kind.shape[:2], 3), bool)
    middle = numpy.zeros_like(suits)
    for suit in range(3):
        suits[..., suit] = (
            (base < 27) & valid & (base // 9 == suit) & opened[..., None]
        ).any(axis=(-1, -2))
        for segment in ("pre", "post"):
            river = f[f"river_{segment}_tile_id"]
            middle[..., suit] |= (
                (f[f"river_{segment}_valid"] > 0)
                & (river < 27)
                & (river % 9 >= 2)
                & (river % 9 <= 6)
                & (river // 9 == suit)
            ).any(axis=-1)
    han += 2 * (
        (count >= 2)
        & (suits.sum(axis=-1) == 1)
        & ((suits | middle).sum(axis=-1) == 3)
    )
    return (early | (han >= 3)).any(axis=-1)


def visible_threat_tensor(features):
    """Return one public threat flag per board, using only inference fields."""
    import tensorflow as tf

    kind = tf.cast(features["meld_type"][:, 1:], tf.int32)
    opened = (kind > 0) & (kind != 4)
    count = tf.reduce_sum(tf.cast(opened, tf.int32), axis=-1)
    early = (
        (features["riichi_state"][:, 1:] > 0)
        | (count >= 3)
        | ((count >= 2) & (features["opponent_discard_count"][:, 1:] >= 9))
    )
    tiles = tf.cast(features["meld_tiles"][:, 1:], tf.int32)
    valid = tiles < 37
    base = tf.gather(
        tf.constant(shanten.BASE_IDS, tf.int32), tf.minimum(tiles, 36)
    )
    first = tf.gather(
        base,
        tf.argmax(tf.cast(valid, tf.int32), axis=-1),
        axis=3,
        batch_dims=3,
    )
    seat = tf.cast(features["seat_wind"][:, 1:, None], tf.int32)
    wind = tf.cast(features["prevailing_wind"][:, None, None], tf.int32)
    dora = tf.gather(
        tf.cast(features["dora_multiplicity"], tf.int32), base, batch_dims=1
    )
    han = (
        tf.cast(first >= 31, tf.int32)
        + tf.cast(first == 27 + seat, tf.int32)
        + tf.cast(first == 27 + wind, tf.int32)
        + tf.reduce_sum(tf.where(valid, dora, 0), axis=-1)
        + tf.reduce_sum(tf.cast((tiles >= 34) & valid, tf.int32), axis=-1)
    )
    han = tf.reduce_sum(tf.where(kind != 0, han, 0), axis=-1)
    suit = tf.range(3)
    suits = tf.reduce_any(
        ((base < 27) & valid & opened[..., None])[..., None]
        & (base[..., None] // 9 == suit),
        axis=(2, 3),
    )
    middle = tf.zeros_like(suits)
    for segment in ("pre", "post"):
        river = tf.cast(features[f"river_{segment}_tile_id"], tf.int32)
        valid = tf.cast(features[f"river_{segment}_valid"], tf.int32) > 0
        middle |= tf.reduce_any(
            (valid & (river < 27) & (river % 9 >= 2) & (river % 9 <= 6))[
                ..., None
            ]
            & (river[..., None] // 9 == suit),
            axis=2,
        )
    flush = (
        (count >= 2)
        & (tf.reduce_sum(tf.cast(suits, tf.int32), axis=-1) == 1)
        & tf.reduce_all(suits | middle, axis=-1)
    )
    return tf.reduce_any(early | (han + 2 * tf.cast(flush, tf.int32) >= 3), -1)


def improving_call_choices(features):
    """Legal call/discard choices that strictly reduce actual shanten."""
    # Family-category inputs clip high shanten; efficiency retains its value.
    distance = features["self_efficiency"][..., 0] * 8
    calls = features["call_discard_legal"].astype(bool) & (
        features["call_discard_shanten"] < distance[..., None, None] + 1
    )
    # Kan efficiency stores actual shanten / 8, before the replacement draw.
    kan = features["kan_legal_mask"][..., 1:].astype(bool) & (
        features["kan_efficiency"][..., 0] * 8 < distance[..., None]
    )
    decline = numpy.zeros((*distance.shape, 1), bool)
    response = numpy.concatenate(
        (
            decline,
            calls.reshape(*distance.shape, 148),
            (kan.any(axis=-1) & (features["response_legal_mask"][..., 3] > 0))[
                ..., None
            ],
        ),
        axis=-1,
    )
    return response, numpy.concatenate((decline, kan), axis=-1)
