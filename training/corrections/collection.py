"""Paired current-hand outcomes at selected frozen-policy decisions."""

import numpy
import tensorflow as tf

from log_dataset import call_states
from model import actions
from model import actor as actor_layers
from model import payment_scoring
from training import root_selection, self_play


def root_scorer(network):
    """Use shared human/root inference for every active policy head."""
    score = root_selection.focus_scorer(network)

    def evaluate(features):
        with tf.device("/CPU:0"):
            batch = {
                "features": {
                    name: tf.convert_to_tensor(value)
                    for name, value in features.items()
                },
                "head": tf.gather(
                    [0, 2, 3, 1, 4],
                    tf.cast(features["decision_phase"], tf.int32),
                ),
            }
            masks = actions.legal_choices(batch["features"])
            batch["legal"] = tf.gather(
                tf.stack(
                    [
                        tf.pad(
                            masks[name],
                            [[0, 0], [0, 150 - masks[name].shape[-1]]],
                        )
                        for name in actions.TRAIN_POLICY_HEADS
                    ],
                    axis=1,
                ),
                batch["head"],
                batch_dims=1,
            )
        return numpy.where(batch["legal"], score(batch)[1], -float("inf"))

    return evaluate


def snapshot(collector, batch, row, actions):
    """Own the decision buffers retained beyond the current collector step."""
    return {
        "snapshot": collector.snapshot(row),
        "features": call_states.select(batch["features"], [row]),
        "head": int(batch["head"][row]),
        "legal": batch["legal"][row].copy(),
        "actions": actions,
        "source": batch["indices"][row].copy(),
    }


def collect(
    predict, root_evaluate, games, seed, *, retain, discover, reference_policy
):
    """Balance six categories and maximize their counterfactual Q gaps.

    Retain the largest-gap proposal per game/category, then jointly assign
    games to categories with equal quotas where feasible. Each chosen game
    supplies one targeted root and one uniform normal root, with two
    continuations each.
    """
    generator = numpy.random.default_rng(seed + 1000000000)
    proposals = {}
    normal = {}
    ordinary_seen = numpy.zeros(games, numpy.int64)
    gaps = numpy.full((games, len(root_selection.CATEGORIES)), -numpy.inf)
    scored = 0

    def capture(collector, batch):
        nonlocal scored
        with tf.device("/CPU:0"):
            preferred = actor_layers.greedy_choices(
                batch["behavior"], batch["head"]
            ).numpy()
        candidates = numpy.flatnonzero(batch["head"] != 4)
        values = numpy.zeros((len(batch["head"]), 150), numpy.float32)
        if len(candidates):
            values[candidates] = root_evaluate(
                call_states.select(batch["features"], candidates)
            )
            scored += len(candidates)
        for row, game in enumerate(batch["indices"][:, 0]):
            ordinary_seen[game] += 1
            if generator.integers(ordinary_seen[game]) == 0:
                legal = numpy.flatnonzero(batch["legal"][row])
                probability = numpy.exp(
                    batch["behavior"][row, legal].astype(numpy.float64)
                )
                normal[int(game)] = snapshot(
                    collector,
                    batch,
                    row,
                    generator.choice(
                        legal, size=2, p=probability / probability.sum()
                    ),
                )
            if batch["head"][row] == 4:
                continue
            selections = root_selection.selections(
                features={
                    name: value[row]
                    for name, value in call_states.base(
                        batch["features"]
                    ).items()
                },
                head=int(batch["head"][row]),
                legal=batch["legal"][row],
                policy=batch["behavior"][row],
                preferred=int(preferred[row]),
                values=values[row],
                sakigiri_actions=batch["sakigiri_actions"][row],
            )
            for name, choices in selections.items():
                category = root_selection.CATEGORIES.index(name)
                pair = root_selection.category_pair(name, choices, values[row])
                gap = abs(values[row, pair[0]] - values[row, pair[1]])
                if gap <= gaps[game, category]:
                    continue
                gaps[game, category] = gap
                proposals[int(game), category] = {
                    **snapshot(collector, batch, row, pair),
                    "selections": selections,
                    "assigned_category": category,
                }

    statistics = discover(capture)
    statistics["q_scored"] = scored
    games_selected, categories_selected = root_selection.choose(
        gaps, int(numpy.isfinite(gaps).any(axis=1).sum()), seed
    )
    roots = {
        int(game): proposals[int(game), int(category)]
        for game, category in zip(games_selected, categories_selected)
    }

    selected = sorted(roots)
    starts = [
        (game, kind, root)
        for game in selected
        for kind, root in (("targeted", roots[game]), ("normal", normal[game]))
    ]
    streams = []
    for game, kind, root in starts:
        for branch, action in enumerate(root["actions"]):
            # Targeted alternatives share a wall. Normal starts are independent
            # policy samples, including when they choose the same root action.
            continuation_seed = (
                seed
                + 1000000000
                + game
                + (games * (branch + 1) if kind == "normal" else 0)
            )
            streams.append(
                self_play.root_continuation(
                    root=root["snapshot"],
                    action=action,
                    seed=continuation_seed,
                    reference_policy=reference_policy,
                )
            )
    payments = []
    reference_probabilities = []
    for branch, (batch, _) in enumerate(
        self_play.collect_streams(predict, streams)
    ):
        row = numpy.flatnonzero(batch["paired_root"])
        assert len(row) == 1
        _, kind, root = starts[branch // 2]
        assert batch["chosen"][row[0]] == root["actions"][branch % 2]
        assert batch["head"][row[0]] == root["head"]
        retain(batch, kind)
        payments.append(batch["payment_points"][row[0]])
        if branch % 2 == 0:
            reference_probabilities.append(
                batch["reference_log_probability"][row[0]]
            )

    features = call_states.concatenate(
        [root["features"] for _, _, root in starts]
    )
    for category, name in enumerate(root_selection.CATEGORIES):
        statistics[f"eligible_games/{name}"] = int(
            numpy.isfinite(gaps[:, category]).sum()
        )
        statistics[f"selected/{name}"] = int(
            (categories_selected == category).sum()
        )
    statistics["selected_roots"] = len(starts)
    statistics["targeted_roots"] = len(selected)
    statistics["normal_roots"] = len(selected)
    statistics["root_continuations"] = 2 * len(starts)
    return {
        "features": features,
        "head": numpy.array(
            [root["head"] for _, _, root in starts], dtype=numpy.int32
        ),
        "reference_log_probability": numpy.asarray(
            reference_probabilities, numpy.float32
        ).reshape(-1, 150),
        "legal": numpy.array(
            [root["legal"] for _, _, root in starts], dtype=bool
        ).reshape(-1, 150),
        "actions": numpy.array(
            [root["actions"] for _, _, root in starts], dtype=numpy.int32
        ).reshape(-1, 2),
        "payment_points": numpy.array(payments, dtype=numpy.int32).reshape(
            -1, 2, int(payment_scoring.PAYMENT_CELLS.sum())
        ),
        "assigned_category": numpy.array(
            [
                root["assigned_category"] if kind == "targeted" else -1
                for _, kind, root in starts
            ],
            dtype=numpy.int8,
        ),
        "categories": numpy.array(
            [
                [
                    kind == "targeted" and name in root["selections"]
                    for name in root_selection.CATEGORIES
                ]
                for _, kind, root in starts
            ],
            dtype=bool,
        ),
        "source": numpy.array(
            [root["source"] for _, _, root in starts], dtype=numpy.int64
        ).reshape(-1, 4),
    }, statistics
