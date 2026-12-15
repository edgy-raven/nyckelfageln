"""Public, model-independent categories for recorded-game sampling."""

import numpy

from log_dataset import call_states, focus_sampling

CATEGORIES = ("threat", "keiten", "calls", "riichi", "south4")
PRIORITY = ("calls", "riichi", "keiten", "south4", "threat")


def choose(categories, budget, seed):
    """Assign first eligible priority; interleave seeded disjoint buckets."""
    generator = numpy.random.default_rng(seed)
    candidates = generator.permutation(
        numpy.flatnonzero(categories.any(axis=1))
    )
    if not len(candidates) or not budget:
        return numpy.empty(0, numpy.int32), numpy.empty(0, numpy.int32)
    priority = numpy.array([CATEGORIES.index(name) for name in PRIORITY])
    owners = priority[categories[candidates][:, priority].argmax(axis=1)]
    buckets = []
    for category in generator.permutation(len(CATEGORIES)):
        rows = candidates[owners == category]
        buckets.extend(
            (rank, int(row), int(category)) for rank, row in enumerate(rows)
        )
    buckets.sort(key=lambda item: item[0])
    selected = numpy.asarray(buckets[:budget], numpy.int32)
    return selected[:, 1], selected[:, 2]


def classify(batch):
    """Classify recorded decisions from public state and legal alternatives."""
    heads = batch["head"].numpy()
    legal = batch["legal"].numpy()
    f = {k: v.numpy() for k, v in call_states.base(batch["features"]).items()}
    metadata = {k: v.numpy() for k, v in batch["metadata"].items()}
    distances = f["discard_action_all_shanten"][
        :, numpy.arange(legal.shape[1]) % 37
    ]
    contrast = legal.any(axis=1) & (
        numpy.where(legal, distances, numpy.inf).min(axis=1)
        != numpy.where(legal, distances, -numpy.inf).max(axis=1)
    )
    discard = (heads == 0) | (heads == 1)
    possible = numpy.zeros((len(heads), len(CATEGORIES)), bool)
    if "stored_visible_threat" in batch:
        stored = batch["stored_visible_threat"].numpy()
        threat = stored == 1
        missing = stored < 0
        if missing.any():
            threat[missing] = focus_sampling.any_visible_threat_batch(
                {name: values[missing] for name, values in f.items()}
            )
    else:
        threat = focus_sampling.any_visible_threat_batch(f)
    possible[:, 0] = discard & (legal.sum(axis=1) >= 2) & threat
    possible[:, 1] = (
        discard
        & contrast
        & (f["live_wall_count"] <= 16)
        & (
            numpy.minimum.reduce(
                [
                    f[n]
                    for n in (
                        "normal_self_shanten",
                        "chiitoitsu_self_shanten",
                        "kokushi_self_shanten",
                    )
                ]
            )
            <= 2
        )
    )
    possible[:, 3] = (
        (heads == 1) & legal[:, :37].any(axis=1) & legal[:, 37:].any(axis=1)
    )
    possible[:, 4] = (legal.sum(axis=1) >= 2) & numpy.array(
        [
            hand.decode().split("-", 1)[0] == "S4"
            for hand in metadata["kyoku_id"]
        ]
    )
    response, kan = focus_sampling.improving_call_choices(f)
    possible[:, 2] = (heads == 2) & (
        legal[:, : response.shape[1]] & response
    ).any(axis=1) | (heads == 3) & (legal[:, : kan.shape[1]] & kan).any(axis=1)
    return possible
