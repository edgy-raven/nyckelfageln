"""Measure warmed supervised training including live focused input sampling."""

import argparse
import contextlib
import json
import pathlib
import time

import numpy as np
import tensorflow as tf

from model import export
from training import distributed, imitation, recorded_data, trainer


def run(args):
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    devices = tf.config.list_physical_devices("GPU")
    assert len(devices) == 1
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.keras.utils.set_random_seed(args.seed)
    group = distributed.LearnerGroup()
    # The small held-out panel supplies shapes only; all timed updates draw
    # from the canonical training sampler and never use validation labels.
    raw = next(iter(tf.data.TFRecordDataset(args.panel).batch(16)))
    with group.strategy.scope():
        features = recorded_data.decode_records(raw)["features"]
        network = export.load_network(args.initial, features)
        if args.mode == "q":
            learner = trainer.CriticTrainer(network, features, 1e-5)
        else:
            learner = imitation.ImitationTrainer(
                network=network,
                features=features,
                learning_rate=1e-5,
                weighted=args.mode == "weighted",
            )
    if args.mode == "q":
        group.bind_critic(learner, args.batch_size)
    else:
        group.bind_imitation(learner, args.batch_size)
    output = pathlib.Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    samples = []
    with contextlib.ExitStack() as contexts:
        batches = recorded_data.input_batches(
            data=args.data,
            group=group,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        contexts.callback(batches.close)
        for step in range(args.warmup + args.steps):
            if args.profile and step == 32:
                tf.profiler.experimental.start(
                    str(output / "profile"),
                    options=tf.profiler.experimental.ProfilerOptions(
                        host_tracer_level=2,
                        python_tracer_level=0,
                        device_tracer_level=1,
                    ),
                )
            if args.profile and step == 36:
                tf.profiler.experimental.stop()
            started = time.monotonic()
            batch = next(batches)
            sampled = time.monotonic()
            metrics = group.update(
                "critic" if args.mode == "q" else "imitation",
                {
                    k: v
                    for k, v in batch.items()
                    if k
                    not in (
                        "metadata",
                        "focus_categories",
                        "focus_assignment",
                    )
                },
                output,
            )
            elapsed = time.monotonic() - started
            assert all(np.isfinite(v).all() for v in metrics.values())
            sample = dict(
                step=step,
                global_count=int(batch["global_count"]),
                local_count=int(batch["local_count"]),
                sampler_seconds=sampled - started,
                update_seconds=elapsed - (sampled - started),
                seconds=elapsed,
            )
            print(json.dumps(sample), flush=True)
            if step >= args.warmup:
                samples.append(sample)
        batch_memory = tf.config.experimental.get_memory_info("GPU:0")
    group.barrier()
    result = dict(
        mode=args.mode,
        batch_size=args.batch_size,
        replicas=group.replicas,
        rank=group.rank,
        samples=samples,
        memory=batch_memory,
        positions_per_second=(
            sum(s["global_count"] for s in samples)
            / sum(s["seconds"] for s in samples)
        ),
        sampler_seconds=float(
            np.median([s["sampler_seconds"] for s in samples])
        ),
        update_seconds=float(np.median([s["update_seconds"] for s in samples])),
    )
    (output / f"rank-{group.rank}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "panel", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--mode", choices=("q", "unweighted", "weighted"), required=True
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2251200)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
