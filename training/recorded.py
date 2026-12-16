"""Q warm-up, unweighted imitation and weighted imitation on recorded games."""

import argparse
import contextlib
import hashlib
import json
import pathlib
import time

import tensorflow as tf

from model import export
from training import (
    auxiliary,
    distributed,
    focus_categories,
    imitation,
    monitor,
    recorded_data,
    reporting,
    self_play,
    trainer,
)


def run(args, contexts):
    policy = args.stage != "q"
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) > 1:
        raise ValueError("Select one learner GPU per worker")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.keras.utils.set_random_seed(args.seed)
    group = distributed.LearnerGroup()
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else 1024 * group.replicas
    )
    if batch_size < group.replicas:
        raise ValueError("Recorded batch size must cover every replica")
    root = pathlib.Path(args.output)
    if group.chief:
        root.mkdir(parents=True)
    with group.strategy.scope():
        features = self_play.initial_features(args.seed)
        network = export.load_network(args.initial, features, fixed_chunks=True)
        if policy:
            learner = imitation.ImitationTrainer(
                network=network,
                features=features,
                learning_rate=args.learning_rate,
                weighted=args.stage == "weighted",
            )
        else:
            learner = trainer.CriticTrainer(
                network=network,
                features=features,
                learning_rate=args.learning_rate,
            )
    summary = (pathlib.Path(args.data) / "dataset_summary.json").read_bytes()
    positions = sum(json.loads(summary)["partition_counts"][:7])
    if group.chief:
        recorded_data.save_weights(network, root / "initial.weights.h5")
        monitor.write_json(
            root / "plan.json",
            {
                **vars(args),
                "method": args.stage,
                "passes": args.passes,
                "policy_target": "recorded action" if policy else None,
                "policy_weighting": (
                    "detached Q(recorded)-E_policy[Q], mean one, 75% ESS"
                    if args.stage == "weighted"
                    else "none"
                ),
                "critic_target": "recorded action and observed outcome",
                "diagnostics_interval": 32 if policy else 1,
                "diagnostics_scope": "exact global metrics on sampled updates",
                "replicas": group.replicas,
                "batch_size": batch_size,
                "sampling": {"natural": 0.5, "focused": 0.5},
                "initial_exposures": 0,
                "initial_steps": 0,
                "pass_seeds": [args.seed + p for p in range(args.passes)],
                "optimizer_state": "fresh",
                "sample_cursor": "fresh",
                "focused_sampling": (
                    "equal available category shares, seeded within category"
                ),
                "focus_categories": list(focus_categories.CATEGORIES),
                "focus_priority": list(focus_categories.PRIORITY),
                "initial_sha256": hashlib.sha256(
                    pathlib.Path(args.initial).read_bytes()
                ).hexdigest(),
                "dataset_sha256": hashlib.sha256(summary).hexdigest(),
                "pass_exposures": positions,
                "expected_exposures": positions * args.passes,
                "learning_rates": {args.stage: args.learning_rate},
                "warmup_steps": args.warmup_steps,
                "loss_coefficients": {
                    "policy_ce": int(policy),
                    "settlement_and_beliefs": auxiliary.BELIEF_WEIGHT,
                    "conditional_q_mse": auxiliary.Q_MSE_WEIGHT,
                },
                "accuracy_sampling": "natural stream only",
            },
        )
    started = time.monotonic()
    exposures = 0
    trained = 0
    steps = 0
    current_pass = 1

    throughput = reporting.Throughput()

    def report(stage, metrics):
        elapsed = time.monotonic() - started - group.paused_seconds
        metrics = {
            **metrics,
            **throughput.update(exposures, elapsed, positions * args.passes),
        }
        status = {
            "stage": stage,
            "pass": current_pass,
            "passes": args.passes,
            "exposures": exposures,
            "reporting_positions": exposures,
            "actor_exposures": trained if policy else 0,
            "critic_exposures": trained,
            "steps": steps,
            "elapsed_seconds": elapsed,
            "throughput_warmup_complete": (steps >= args.warmup_steps + 128),
            "updated_at": time.time(),
            **metrics,
        }
        monitor.write_json(root / "status.json", status)
        with (root / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(status) + "\n")
        reporting.write_metrics(
            root,
            stage=stage,
            step=exposures,
            metrics=metrics,
            **{"pass": current_pass},
        )
        if steps and steps % 256 == 0:
            recorded_data.save_weights(network, root / "latest.weights.h5")

    update_kind = "imitation" if policy else "critic"
    if policy:
        group.bind_imitation(learner, batch_size, diagnostics_interval=32)
    else:
        group.bind_critic(learner, batch_size)
    if group.chief:
        report(args.stage, {})
    complete = True
    for current_pass in range(1, args.passes + 1):
        batches = recorded_data.input_batches(
            data=args.data,
            group=group,
            batch_size=batch_size,
            seed=args.seed + current_pass - 1,
            exposure_budget=positions * current_pass - exposures,
        )
        contexts.callback(batches.close)
        group.barrier()
        batch_requested = time.monotonic()
        for batch in batches:
            input_seconds = time.monotonic() - batch_requested
            update = {
                name: value
                for name, value in batch.items()
                if name
                not in (
                    "metadata",
                    "focus_categories",
                    "focus_assignment",
                )
            }
            learner.optimizer.learning_rate.assign(
                args.learning_rate * min((steps + 1) / args.warmup_steps, 1.0)
            )
            timings = {} if group.chief else None
            metrics = group.update(update_kind, update, root, timings=timings)
            if metrics is None:
                complete = False
                break
            exposures += int(batch["global_count"])
            trained += int(metrics["trained_positions"])
            steps += bool(metrics["trained_positions"])
            if group.chief:
                report(
                    args.stage,
                    {
                        **{name: float(v) for name, v in metrics.items()},
                        **timings,
                        "input_seconds": input_seconds,
                    },
                )
            batch_requested = time.monotonic()
        if not complete:
            break
        assert exposures == positions * current_pass
        if group.chief:
            recorded_data.save_weights(
                network, root / f"pass-{current_pass}.weights.h5"
            )
    group.barrier()
    if complete:
        assert exposures == positions * args.passes
    if group.chief:
        recorded_data.save_weights(network, root / "latest.weights.h5")
        if complete:
            recorded_data.save_weights(network, root / "final.weights.h5")
            monitor.write_json(
                root / "training-complete.json",
                {
                    "weights": str(root / "final.weights.h5"),
                    "passes": args.passes,
                    "exposures": exposures,
                    "steps": steps,
                },
            )
            report("complete", {})
        else:
            report("stopped", {})
    group.barrier()
    if not complete:
        raise SystemExit("Recorded training stopped cooperatively")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument(
        "--stage",
        choices=("q", "unweighted", "weighted"),
        required=True,
    )
    parser.add_argument("--batch-size", type=int, help="Global recorded batch")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=256)
    with contextlib.ExitStack() as contexts:
        run(parser.parse_args(), contexts)


if __name__ == "__main__":
    main()
