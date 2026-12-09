"""Collect balanced root reruns and read their packed training shards."""

import json

import numpy
import tensorflow as tf

from log_dataset import call_states
from model import actions, critic
from training import auxiliary, monitor
from training.corrections import collection, matches


def select(rows, indices):
    return {
        "features": call_states.packed_select(rows["features"], indices),
        **{
            name: tf.nest.map_structure(lambda array: array[indices], value)
            for name, value in rows.items()
            if name != "features"
        },
    }


def concatenate(rows, concatenate_features=call_states.packed_concatenate):
    return {
        "features": concatenate_features([row["features"] for row in rows]),
        **{
            name: tf.nest.map_structure(
                lambda *arrays: numpy.concatenate(arrays),
                *[row[name] for row in rows],
            )
            for name in rows[0]
            if name != "features"
        },
    }


def pack_rows(batch, packing):
    """Pack learner features and map head-local choices to critic actions."""
    with tf.device("/CPU:0"):
        chosen = critic.chosen_actions(
            batch["features"],
            {
                name: numpy.where(batch["head"] == head, batch["chosen"], -1)
                for head, name in enumerate(actions.TRAIN_POLICY_HEADS)
            },
        ).numpy()
    return {
        **batch,
        "features": call_states.pack_numpy(batch["features"], packing),
        "chosen": chosen,
    }


def write_rows(path, rows):
    """Atomically publish a packed shard of labeled continuation outcomes."""
    pending = path.with_suffix(".partial.npz")
    numpy.savez_compressed(
        file=pending,
        **{
            "features/" + name: value
            for name, value in call_states.flatten(rows["features"]).items()
        },
        **{"label/" + name: value for name, value in rows["labels"].items()},
        **{
            name: value
            for name, value in rows.items()
            if name not in ("features", "labels")
        },
    )
    pending.replace(path)


def batches(paths, packing, batch_size, seed, localize=None):
    generator = numpy.random.default_rng(seed)
    pending = []
    count = 0
    for file_index in generator.permutation(len(paths)):
        with numpy.load(paths[file_index]) as archive:
            rows = {
                "features": call_states.unflatten(
                    {
                        name.removeprefix("features/"): archive[name]
                        for name in archive.files
                        if name.startswith("features/")
                    }
                ),
                "labels": {
                    name: archive["label/" + name] for name in auxiliary.LABELS
                },
                **{
                    name: archive[name]
                    for name in archive.files
                    if not name.startswith(("features/", "label/"))
                },
            }
        indices = generator.permutation(len(rows["chosen"]))
        for begin in range(0, len(indices), batch_size):
            pending.append(select(rows, indices[begin : begin + batch_size]))
            count += len(pending[-1]["chosen"])
            if count >= batch_size:
                combined = concatenate(pending)
                yield unpack(
                    select(combined, numpy.arange(batch_size)),
                    packing,
                    localize,
                )
                pending = [select(combined, numpy.arange(batch_size, count))]
                count -= batch_size
    if count:
        yield unpack(concatenate(pending), packing, localize)


def unpack(rows, packing, localize):
    with tf.device("/CPU:0"):
        batch = tf.nest.map_structure(tf.convert_to_tensor, rows)
        if localize is not None:
            batch = localize(batch)
        batch["features"] = call_states.unpack(batch["features"], packing)
        return batch


class ReferenceClient:
    """Keep the fixed model in the learner while workers replay and label."""

    def __init__(self, request):
        self.request = request

    def distribution(self, events, requests, heads, legal):
        return self.request("reference", (events, requests, heads, legal))


def collect_jobs(jobs, predict, request):
    """Run complete seeded chunks through the shared inference scheduler."""
    completed = []
    for job in jobs:
        collect_chunk(
            **job,
            predict=predict,
            root_evaluate=lambda features: request("q", features),
            reference_policy=ReferenceClient(request),
        )
        completed.append(job["begin"])
    return completed


def collect_chunk(
    *,
    root,
    round_number,
    recorded,
    order,
    begin,
    seed,
    predict,
    root_evaluate,
    packing,
    reference_policy,
):
    """Retain one globally numbered chunk, independent of collector rank."""
    rollout_files = []
    rollout_positions = {"targeted": 0, "normal": 0}

    def retain(batch, source):
        path = root / (
            f"round-{round_number}-{begin:05d}-{source}-"
            f"{len(rollout_files):05d}-rollouts.npz"
        )
        rows = {
            name: batch[name]
            for name in (
                "features",
                "labels",
                "head",
                "legal",
                "reference_log_probability",
                "chosen",
                "payment_points",
                "ending_kind",
                "ending_source",
                "ending_tenpai",
                "paired_root",
            )
        }
        write_rows(path, pack_rows(rows, packing))
        rollout_files.append(path.name)
        rollout_positions[source] += len(batch["head"])

    selected = order[begin : begin + 32]
    batch, collected = collection.collect(
        predict=predict,
        root_evaluate=root_evaluate,
        games=len(selected),
        seed=seed + begin * 4,
        retain=retain,
        reference_policy=reference_policy,
        discover=lambda capture: matches.discover(
            predict=predict,
            games=[recorded[index] for index in selected],
            capture=capture,
        ),
    )
    path = root / f"round-{round_number}-{begin:05d}-roots.npz"
    numpy.savez_compressed(
        file=path,
        **{
            "features/" + name: value
            for name, value in batch["features"].items()
        },
        **{name: value for name, value in batch.items() if name != "features"},
        match_index=selected[batch["source"][:, 0]],
    )
    monitor.write_json(
        root / f"round-{round_number}-{begin:05d}-collection.json",
        {
            "counts": collected,
            "positions": rollout_positions,
            "files": rollout_files,
        },
    )


def collect(
    *,
    root,
    round_number,
    match_directory,
    recorded,
    order,
    seed,
    predict,
    root_evaluate,
    packing,
    report,
    reference_policy,
    workers,
    group=None,
):
    """Run seeded 32-game chunks on CPU pools attached to each learner.

    Chief merges completed chunks in source order after each replica wave.
    """
    rank = group.rank if group is not None else 0
    replicas = group.replicas if group is not None else 1
    rollout_files = []
    counts = {}
    rollout_positions = {"targeted": 0, "normal": 0}
    completed = 0
    wave_size = 32 * replicas * workers.workers
    for wave in range(0, len(order), wave_size):
        stopped = int((root / "STOP").exists())
        if group is not None:
            stopped = int(group.sum_counts(tf.constant(stopped)))
        if stopped:
            break
        workers.collect(
            predict,
            [
                dict(
                    root=root,
                    round_number=round_number,
                    recorded=recorded,
                    order=order,
                    begin=begin,
                    seed=seed,
                    packing=packing,
                )
                for begin in range(
                    wave + 32 * rank,
                    min(wave + wave_size, len(order)),
                    32 * replicas,
                )
            ],
            root_evaluate=root_evaluate,
            reference_policy=reference_policy,
        )
        if group is not None:
            group.barrier()
        if rank == 0:
            for begin in range(wave, min(wave + wave_size, len(order)), 32):
                chunk = json.loads(
                    (
                        root
                        / f"round-{round_number}-{begin:05d}-collection.json"
                    ).read_text()
                )
                for name, value in chunk["counts"].items():
                    counts[name] = counts.get(name, 0) + value
                for source, value in chunk["positions"].items():
                    rollout_positions[source] += value
                rollout_files.extend(chunk["files"])
                completed += min(32, len(order) - begin)
            report(
                "collecting-roots",
                {
                    **counts,
                    "collection_workers": replicas * workers.workers,
                    **{
                        "positions/" + name: value
                        for name, value in rollout_positions.items()
                    },
                },
            )
    if rank == 0:
        monitor.write_json(
            root / f"round-{round_number}-rollouts.json",
            {
                "positions": rollout_positions,
                "files": rollout_files,
                "match_source": str(match_directory),
                "games": [recorded[index] for index in order[:completed]],
                "features": "sparse-call PackedBatch",
                "auxiliary_labels": list(auxiliary.LABELS),
                "reference_policy": reference_policy.provenance,
                "reference_log_probability": {
                    "dtype": "float32",
                    "shape": [150],
                },
                "chosen": "critic-action-index",
            },
        )
