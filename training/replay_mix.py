"""Distribute scored match units without splitting matched actions."""

import gzip
import itertools

import numpy as np


def units(path):
    with gzip.open(path, "rb") as stream:
        pair = []
        while header := stream.read(5):
            if len(header) != 5 or header[0] not in (0, 1):
                raise ValueError("Invalid replay header")
            size = int.from_bytes(header[1:], "little")
            row = stream.read(size)
            if not size or len(row) != size:
                raise ValueError("Invalid replay row")
            if header[0]:
                pair.append(row)
                if len(pair) == 2:
                    yield tuple(pair)
                    pair.clear()
            elif pair:
                raise ValueError("Broken pair")
            else:
                yield (row,)
        if pair:
            raise ValueError("Incomplete replay pair")


def schedule(local, size, steps, seed):
    """Spread pairs across updates, starting at even chunk offsets."""
    rng = np.random.default_rng(seed)
    pairs = [u for u in local if len(u) == 2]
    singles = [u[0] for u in local if len(u) == 1]
    rng.shuffle(pairs)
    rng.shuffle(singles)
    available = steps * size - 2 * len(pairs)
    total = len(singles)
    slots = used = 0
    singles = iter(singles)
    if size % 2 or total > available:
        raise ValueError("Need even replica batches with room for all pairs")
    for step in range(steps):
        group = pairs[step::steps]
        rows = [row for unit in group for row in unit]
        count = len(rows)
        # Fill each slot once. A rank with no rows left still participates.
        slots += size - count
        end = slots * total // max(available, 1)
        rows.extend(itertools.islice(singles, end - used))
        used = end
        yield rows, count
    if next(singles, None) is not None:
        raise ValueError("Match schedule dropped singles")
