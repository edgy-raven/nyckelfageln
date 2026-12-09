"""Structural Mahjong distances and available improving continuations."""

import numpy

from log_dataset import _native_collection

BASE_IDS = numpy.array(list(range(34)) + [4, 13, 22, 0])


def calculate_families(counts):
    return _native_collection.shanten_families(bytes(map(int, counts)))


def calculate_shanten(counts, all_forms=True):
    return _native_collection.shanten(bytes(map(int, counts)), bool(all_forms))


def calculate_yaku_shanten(counts, melds=()):
    """Exact tanyao, flush and outside distances; 14 is impossible.

    Counts exclude fixed melds. Each meld contains three or four base tile IDs.
    Distances are missing draws minus one, with physical copy limits but no
    public-availability constraint. Flush includes honitsu and chinitsu.
    Outside includes chanta, junchan, honroutou and chinroutou: every group
    and pair contains a terminal or honor. Closed seven pairs is included.
    """
    return _native_collection.yaku_shanten(
        bytes(map(int, counts)),
        bytes(
            int(tile)
            for meld in melds
            for tile in (*meld, *([34] * (4 - len(meld))))
        ),
    )


def improving(counts, unavailable=None, all_forms=True):
    distance, mask = _native_collection.improving_tiles(
        bytes(map(int, counts)), bool(all_forms)
    )
    tiles = [tile for tile in range(34) if mask & (1 << tile)]
    unseen = 4 - numpy.asarray(counts if unavailable is None else unavailable)
    return distance, tiles, int(unseen[tiles].sum())


TILE_NAMES = tuple(
    [f"{rank}{suit}" for suit in "mps" for rank in range(1, 10)]
    + ["E", "S", "W", "N", "P", "F", "C"]
    + ["5mr", "5pr", "5sr"]
)
TILE_CODES = {tile: code for code, tile in enumerate(TILE_NAMES)}


def mjai_tile_code(tile):
    return TILE_CODES[tile]


def base_id(tile):
    return int(
        BASE_IDS[mjai_tile_code(tile) if isinstance(tile, str) else tile]
    )


def is_red(tile):
    return (mjai_tile_code(tile) if isinstance(tile, str) else tile) >= 34


def tenpai_paths(counts, unavailable, tile_ids=None):
    """Copy-weighted shortest routes, or None if the search is incomplete."""
    if int(numpy.sum(counts)) % 3 == 1:
        mask = 1 << 34
    else:
        cuts = (
            numpy.flatnonzero(counts)
            if tile_ids is None
            else numpy.unique(BASE_IDS[numpy.asarray(tile_ids, int)])
        )
        mask = sum(1 << int(cut) for cut in cuts)
    routes = _native_collection.tenpai_routes(
        bytes(map(int, counts)), bytes(map(int, unavailable)), mask
    )
    if routes is None:
        return None
    hands, weights = routes
    return (
        numpy.frombuffer(hands, numpy.uint8).reshape(-1, 34).copy(),
        numpy.asarray(weights, numpy.uint64),
    )
