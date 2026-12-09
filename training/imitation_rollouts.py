"""Focused human roots with paired actions for hand continuations."""

import contextlib
import json
import pathlib
import time

import numpy
import tensorflow as tf

from log_dataset import call_states, records, root_states
from model import actor as actor_layers
from training import restoration, root_selection
from training.corrections import rollouts


def candidate_rows(batch, seed):
    """Choose unique eligible roots before the shared training forward pass."""
    count = int(batch["local_count"])
    if not count:
        return numpy.empty(0, dtype=numpy.int32)
    metadata = {
        name: value.numpy()[:count] for name, value in batch["metadata"].items()
    }
    if any(
        records.game_partition(game_id.decode()) >= 7
        for game_id in metadata["game_id"]
    ):
        raise ValueError("Imitation rollouts cannot use held-out games")
    heads = batch["head"].numpy()[:count]
    eligible = restoration.trainable_decisions(
        batch["features"], batch["head"], batch["legal"]
    ).numpy()[:count]
    phases = batch["features"]["decision_phase"].numpy()[:count]
    # The settlement critic has one win candidate, not separate accept/skip Q.
    eligible &= (heads != 4) & batch["focus_categories"].numpy()[:count].any(
        axis=1
    )
    candidates = []
    seen = set()
    for row in numpy.flatnonzero(eligible):
        identity = tuple(metadata[name][row] for name in metadata) + (
            int(phases[row]),
        )
        if identity not in seen:
            seen.add(identity)
            candidates.append(int(row))
    candidates = numpy.asarray(candidates, dtype=numpy.int32)
    selected, _ = root_selection.choose(
        batch["focus_gaps"].numpy()[candidates], 128, seed
    )
    return candidates[selected]


def select_seeds(
    *, batch, candidates, scores, seed, decisions_per_continuation, stop
):
    """Balance root categories and rank their pre-update Q contrasts."""
    count = int(batch["local_count"])
    metadata = {
        name: value.numpy()[:count] for name, value in batch["metadata"].items()
    }
    heads = batch["head"].numpy()[:count]
    policy = scores
    preferred = actor_layers.greedy_choices(policy, heads[candidates]).numpy()
    selected = []
    order, assigned = root_selection.choose(
        batch["focus_gaps"].numpy()[candidates], len(candidates), seed
    )
    for local, category in zip(order, assigned):
        row = candidates[local]
        if stop.exists():
            return []
        expert = int(batch["expert"][row])
        choices = numpy.flatnonzero(batch["focus_actions"][row].numpy())
        categories = [
            category
            for category, eligible in zip(
                root_selection.CATEGORIES,
                batch["focus_categories"][row].numpy(),
            )
            if eligible
        ]
        comparators = {
            expert,
            int(batch["reference_choice"][row]),
            int(preferred[local]),
        }
        selected.append(
            (
                int(row),
                {
                    "actions": sorted(set(choices) | comparators),
                    "categories": categories,
                    "kind": "targeted",
                    "seed": seed + int(row),
                    "assigned_category": root_selection.CATEGORIES[category],
                    "q_gap": float(batch["focus_gaps"][row, category]),
                },
            )
        )
    retained = []
    continuations = 0
    for row, selection in selected:
        if continuations * decisions_per_continuation >= count:
            break
        retained.append((row, selection))
        continuations += len(selection["actions"])
    if not retained:
        return []
    return [
        {
            "game_id": metadata["game_id"][position].decode(),
            "kyoku_id": metadata["kyoku_id"][position].decode(),
            "decision_index": int(metadata["decision_index"][position]),
            "actor": int(metadata["actor"][position]),
            "phase": int(batch["features"]["decision_phase"][position]),
            "head": int(heads[position]),
            **selection,
            "affinity": affinity,
        }
        for (position, selection), affinity in zip(
            retained,
            tf.gather(
                batch["labels"]["candidate_yaku_affinity"],
                [position for position, _ in retained],
            ).numpy(),
        )
    ]


def collect_window(*, data, **kwargs):
    """Own SQLite readers in the collection thread, never the learner thread."""
    started = time.monotonic()
    with contextlib.closing(
        root_states.Store(pathlib.Path(data) / "root-states")
    ) as source:
        rows, statistics = collect(source=source, **kwargs)
    statistics["collection_seconds"] = time.monotonic() - started
    (kwargs["directory"] / "statistics.json").write_text(
        json.dumps(statistics) + "\n"
    )
    return rows, statistics


def collect(
    *,
    source,
    seeds,
    decision_target,
    predict,
    packing,
    directory,
    stop,
    reference_policy,
    workers,
):
    """Run the accumulated starts together, with one continuation/action."""
    statistics = {
        "roots": 0,
        "continuations": 0,
        "simulated_decisions": 0,
        "decision_target": decision_target,
        "targeted_roots": 0,
    }
    receipt = []
    reference_logs = []
    actions_in_order = []

    jobs = []
    for selection in seeds:
        if stop.exists():
            break
        root = source.root(
            **{
                name: selection[name]
                for name in (
                    "game_id",
                    "kyoku_id",
                    "decision_index",
                    "actor",
                    "phase",
                )
            }
        )
        payload = root.dumps()
        reference_logs.append(json.loads(payload)["game"]["logs"])
        wall_seeds = [selection["seed"]] * len(selection["actions"])
        receipt.append(
            {
                name: value
                for name, value in selection.items()
                if name not in ("affinity", "seed")
            }
            | {"wall_seeds": [[start] for start in wall_seeds]}
        )
        statistics["targeted_roots"] += 1
        assigned = "assigned/" + selection["assigned_category"]
        statistics[assigned] = statistics.get(assigned, 0) + 1
        for category in selection["categories"]:
            statistics[category] = statistics.get(category, 0) + 1
        actions_in_order.extend(selection["actions"])
        jobs.append(
            {
                "root": payload,
                "actions": selection["actions"],
                "wall_seeds": wall_seeds,
                "affinity": selection["affinity"],
            }
        )

    completed = workers.collect(predict, jobs)
    statistics["simulated_decisions"] = sum(
        counts["simulated_decisions"] for _, counts in completed
    )
    retained = []
    for action, (rollout, _) in zip(actions_in_order, completed):
        assert len(rollout["chosen"]) == 1
        assert (rollout["chosen"] == action).all()
        retained.append(
            {
                name: value
                for name, value in rollout.items()
                if name not in ("behavior", "paired_root")
            }
        )
    statistics["roots"] = len(receipt)
    statistics["continuations"] = sum(len(row["actions"]) for row in receipt)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "roots.json").write_text(json.dumps(receipt) + "\n")
    (directory / "statistics.json").write_text(json.dumps(statistics) + "\n")
    if not retained:
        return None, statistics
    rows = rollouts.pack_rows(
        rollouts.concatenate(
            retained, concatenate_features=call_states.concatenate
        ),
        packing,
    )
    offsets = numpy.cumsum([0] + [len(row["actions"]) for row in receipt])
    probabilities = reference_policy.distribution_many(
        [
            (
                events,
                [(len(events) - 1, selection["actor"], selection["phase"])],
                rows["head"][offset : offset + 1],
                rows["legal"][offset : offset + 1],
            )
            for events, selection, offset in zip(
                reference_logs, receipt, offsets[:-1]
            )
        ]
    )
    rows["reference_log_probability"] = numpy.repeat(
        probabilities, numpy.diff(offsets), axis=0
    )
    rollouts.write_rows(directory / "outcomes.npz", rows)
    return rows, statistics


def batches(rows, human, group, batch_size):
    """Equal update counts across ranks, with zero-mass empty-rank padding."""
    count = 0 if rows is None else len(rows["chosen"])
    local_size = (batch_size + group.replicas - 1) // group.replicas
    maximum = int(group.maximum(tf.constant(count, tf.int32)))
    if rows is None:
        rows = {
            "reference_log_probability": numpy.zeros((1, 150), numpy.float32),
            "features": call_states.pack_numpy(
                call_states.select(
                    tf.nest.map_structure(
                        lambda value: value.numpy(), human["features"]
                    ),
                    [0],
                ),
                group.packing,
            ),
            **{
                name: tf.nest.map_structure(
                    lambda value: value.numpy()[:1], human[name]
                )
                for name in (
                    "head",
                    "legal",
                    "chosen",
                    "payment_points",
                    "ending_kind",
                    "ending_source",
                    "ending_tenpai",
                    "labels",
                )
            },
        }
    for begin in range(0, maximum, local_size):
        selected = rollouts.select(
            rows,
            numpy.minimum(
                numpy.arange(begin, begin + local_size), max(count, 1) - 1
            ),
        )
        yield {
            **rollouts.unpack(selected, group.packing, None),
            "local_count": tf.constant(max(0, min(local_size, count - begin))),
            "global_count": tf.constant(0),
        }
