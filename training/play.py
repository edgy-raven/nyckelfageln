"""Collect with the current policy, fit Q/beliefs, then improve that policy."""

import argparse
import hashlib
import pathlib
import time

import numpy
import tensorflow as tf

from log_dataset import call_states
from model import export
from training import (
    auxiliary,
    distributed,
    monitor,
    policy_improvement,
    recorded_data,
    reporting,
    rollout_data,
    self_play,
    trainer,
)


def batches(rows, group, seed):
    """Keep all replicas participating through uneven local replay tails."""
    count = len(rows["chosen"])
    order = numpy.random.default_rng(seed).permutation(count)
    maximum = int(group.maximum(tf.constant(count)))
    for begin in range(0, maximum, group.local_batch):
        local_count = min(max(count - begin, 0), group.local_batch)
        indices = order[
            numpy.minimum(begin + numpy.arange(group.local_batch), count - 1)
        ]
        batch = rollout_data.select(rows, indices)
        batch["features"] = call_states.unpack(batch["features"], group.packing)
        global_count = int(group.sum_counts(tf.constant(local_count)))
        yield {
            **batch,
            "local_count": local_count,
            "global_count": global_count,
        }


def run(args):
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) > 1:
        raise ValueError("Select one learner GPU per worker")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.keras.utils.set_random_seed(args.seed)
    group = distributed.LearnerGroup()
    if (
        args.games_per_round < group.replicas
        or args.games_per_round % group.replicas
    ):
        raise ValueError("Games per round must divide evenly across replicas")
    if args.batch_size % group.replicas:
        raise ValueError("Batch size must divide evenly across replicas")
    root = pathlib.Path(args.output)
    if group.chief:
        root.mkdir(parents=True)
    group.barrier()
    root.mkdir(parents=True, exist_ok=True)
    local_games = args.games_per_round // group.replicas
    with group.strategy.scope():
        features = self_play.initial_features(args.seed)
        network = export.load_network(args.initial, features, fixed_chunks=True)
        mirror = export.load_network(args.initial, features, fixed_chunks=True)
        mirror.trainable = False
        critic = trainer.CriticTrainer(network, features, args.learning_rate)
        actor = policy_improvement.MirrorTrainer(
            network=network, mirror=mirror, learning_rate=args.learning_rate
        )
    group.bind(actor, critic, args.batch_size)
    predict = self_play.predictor(network.actor)
    started = time.monotonic()
    exposures = steps = completed_games = 0
    throughput = reporting.Throughput()
    if group.chief:
        monitor.write_json(
            root / "plan.json",
            {
                **vars(args),
                "replicas": group.replicas,
                "initial_sha256": hashlib.sha256(
                    pathlib.Path(args.initial).read_bytes()
                ).hexdigest(),
                "opponents": "current own policy at collection-window start",
                "mirror": "same own-policy snapshot before critic fitting",
                "external_policies": [],
                "mirror_kl_coefficient": 0.3,
                "optimizer": (
                    "fresh AdamW for critic and actor; retained across rounds"
                ),
                "initial_steps": 0,
                "initial_exposures": 0,
            },
        )
    complete = True
    for round_number in range(args.rounds):
        mirror.set_weights(network.get_weights())
        seed = args.seed + round_number * group.replicas + group.rank
        batch, counts = self_play.collect(
            predict, local_games, seed, with_labels=True
        )
        batch["labels"] = {
            name: batch["labels"][name] for name in auxiliary.LABELS
        }
        # The mirror is evaluated from this checkpoint; no external logits
        # or persistent teacher fields are required in generated records.
        rows = rollout_data.pack_rows(batch, critic.feature_packing)
        shard = root / f"round-{round_number + 1}-rank-{group.rank}.npz"
        rollout_data.write_rows(shard, rows)
        completed_games += int(group.sum_counts(tf.constant(counts["games"])))
        group.barrier()
        for phase in ("critic", "actor"):
            learner = critic if phase == "critic" else actor
            for batch in batches(rows, group, seed):
                learner.optimizer.learning_rate.assign(
                    args.learning_rate
                    * min(
                        (int(learner.optimizer.iterations) + 1)
                        / args.warmup_steps,
                        1.0,
                    )
                )
                metrics = group.update(phase, batch, root)
                if metrics is None:
                    complete = False
                    break
                exposures += int(batch["global_count"])
                steps += 1
                if group.chief:
                    elapsed = time.monotonic() - started - group.paused_seconds
                    monitor.write_json(
                        root / "status.json",
                        {
                            "stage": "self-play-" + phase,
                            "round": round_number + 1,
                            "rounds": args.rounds,
                            "games": completed_games,
                            "steps": steps,
                            "exposures": exposures,
                            "elapsed_seconds": elapsed,
                            **{
                                name: float(value)
                                for name, value in metrics.items()
                            },
                            **throughput.update(exposures, elapsed, exposures),
                            "stage_eta_seconds": None,
                        },
                    )
            if not complete:
                break
        if group.chief:
            recorded_data.save_weights(network, root / "latest.weights.h5")
        if not complete:
            break
    group.barrier()
    if group.chief and complete:
        recorded_data.save_weights(network, root / "final.weights.h5")
        monitor.write_json(
            root / "training-complete.json",
            {
                "stage": "complete",
                "rounds": args.rounds,
                "games": completed_games,
                "steps": steps,
                "exposures": exposures,
            },
        )
    if not complete:
        raise SystemExit("Self-play stopped cooperatively")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "output"):
        parser.add_argument("--" + name, required=True)
    for name in ("rounds", "games-per-round", "batch-size", "seed"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=256)
    args = parser.parse_args()
    if (
        min(
            args.rounds,
            args.games_per_round,
            args.batch_size,
            args.warmup_steps,
        )
        <= 0
    ):
        parser.error("Budgets and batch/warmup sizes must be positive")
    run(args)


if __name__ == "__main__":
    main()
