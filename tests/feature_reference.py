"""NumPy scoring inputs for isolated completion-head tests."""

import numpy


def public_scoring_features(packed):
    """Independent NumPy oracle for cached fixed-meld scoring contributions."""
    candidate_melds = (
        numpy.eye(35, dtype=numpy.int8)[packed["candidate_meld_tiles"]][
            ..., :34, None
        ]
        * numpy.eye(5, dtype=numpy.int8)[packed["candidate_meld_types"]][
            ..., None, :
        ]
    ).sum(axis=-3)
    packed["public_bonus"][...] = (
        (
            numpy.take_along_axis(
                packed["dora_multiplicity"][..., None, None, :],
                numpy.array([*range(34), 4, 13, 22, 0])[packed["meld_tiles"]],
                axis=-1,
            )
            + ((packed["meld_tiles"] >= 34) & (packed["meld_tiles"] < 37))
        )
        * (packed["meld_tiles"] < 37)
    ).sum(axis=(-1, -2))
    tiles = numpy.arange(34)
    packed["candidate_fu"][...] = (
        candidate_melds
        * numpy.array([0, 2, 8, 16, 8])
        * (1 + ((tiles >= 27) | (tiles % 9 == 0) | (tiles % 9 == 8)))[:, None]
    ).sum(axis=(-1, -2))
