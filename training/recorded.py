"""Fit scored matches before each recorded imitation pass."""

import argparse
import contextlib
import gc
import hashlib
import json
import pathlib
import time

import tensorflow as tf

from log_dataset import dataset_archive
from model import export
from training import (
    MATCHES_PER_CYCLE,
    PASSES,
    auxiliary,
    distributed,
    focus_categories,
    imitation,
    match_learning,
    monitor,
    partitioning,
    q_boost,
    recorded_data,
    reporting,
    self_play,
)

LEARNING_RATES = {"weighted": 5e-6, "unweighted": 1e-5}
WARMUP_STEPS = 256


def build_learner(initial, features, weighted):
    network = export.load_network(initial, features, fixed_chunks=True)
    teacher_net = None
    if weighted:
        teacher_net = export.load_network(initial, features, fixed_chunks=True)
        teacher_net.trainable = False
    match_predict = q_boost.predictor(network)
    learner = imitation.ImitationTrainer(
        network=network,
        features=features,
        learning_rate=LEARNING_RATES["weighted" if weighted else "unweighted"],
        weighted=weighted,
    )
    return learner, teacher_net, match_predict


def human_update(batch, predict):
    update = {
        k: v
        for k, v in batch.items()
        if k not in ("metadata", "focus_categories", "focus_assignment")
    }
    # Only match rows train conditional Q. Human RMSE uses observed J.
    update["q_adjustment"] = tf.zeros_like(batch["chosen"], tf.float32)
    if predict is not None:
        update["frozen"] = predict(
            batch["features"], batch["head"], batch["legal"], batch["chosen"]
        )
    return update


def await_replay(group, root, path):
    """Wait for the scored replay on every rank, honoring pause and stop."""
    while True:
        stopped, ready = group.control(root, int(path.is_file()))
        if stopped:
            return False
        if int(ready) == group.replicas:
            return True
        time.sleep(3)


def replay_for_pass(root, initial, queued, number):
    """One archive of lookahead lets scoring overlap the next update."""
    if number == 1:
        return pathlib.Path(initial)
    if queued and number == 2:
        return pathlib.Path(queued)
    source = number - (2 if queued else 1)
    return root / f"replay-{source}.gz"


def verify_cycle(*, counts, partition_size, eligible_positions):
    eligible, censored = map(int, counts)
    if eligible + censored != partition_size:
        raise ValueError("Incomplete distributed Q scan")
    if eligible_positions is not None and eligible != eligible_positions:
        raise ValueError("Eligible count changed since pass planning")


def run(args, contexts):
    summary = dataset_archive.read(args.data, "dataset_summary.json")
    inventory = json.loads(summary)
    if inventory.get("temporal", {}).get("sample"):
        raise ValueError("Use a complete dataset for recorded training")
    partition_size = sum(inventory["partition_counts"][:7])
    positions = args.eligible_positions
    if positions is None:
        positions = partition_size
    if not 0 < positions <= partition_size:
        raise ValueError("Invalid eligible position count")
    del inventory
    weighted = args.stage == "weighted"
    intervals = MATCHES_PER_CYCLE if weighted else 1
    passes = PASSES * intervals
    total = positions * PASSES
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) > 1:
        raise ValueError("Select one learner GPU per worker")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.keras.utils.set_random_seed(args.seed)
    group = distributed.LearnerGroup()
    batch_size = args.batch_size
    if batch_size < group.replicas:
        raise ValueError("Recorded batch size must cover every replica")
    root = pathlib.Path(args.output)
    if group.chief:
        root.mkdir(parents=True)
    group.barrier()
    # Other hosts also publish their rank-local match trace receipts.
    if not group.chief:
        root.mkdir(parents=True, exist_ok=True)
    with group.strategy.scope():
        features = self_play.initial_features(args.seed)
        learner, teacher_net, match_predict = build_learner(
            args.initial, features, weighted
        )
        network = learner.network
        predict = q_boost.sampled_teacher(teacher_net) if weighted else None
    if group.chief:
        recorded_data.save_weights(network, root / "initial.weights.h5")
        monitor.write_json(
            root / "plan.json",
            {
                **vars(args),
                "method": args.stage,
                "passes": passes,
                "policy_target": "recorded action",
                "policy_weighting": (
                    "exp(min(gap, 0) / 0.005 J), mean one"
                    if weighted
                    else "none"
                ),
                "frozen_imitation_gaps": weighted,
                "policy_loss": (
                    "recorded cross-entropy plus centered legal score MSE"
                    if weighted
                    else "recorded cross-entropy"
                ),
                "human_updates": "private actor and current beliefs",
                "critic_target": "observed J with survival Q corrections",
                "forecast_trace": (
                    "Logged Expected SARSA(1) for terminal events, "
                    "first-tenpai routes, reach, joint yaku and score"
                ),
                "boost_from_pass": 1,
                "trace_lambda": 1.0,
                "human_advantages": (
                    "sampled frozen teacher" if weighted else None
                ),
                "human_q_diagnostic": "observed J",
                "diagnostics_interval": 32,
                "diagnostics_scope": "exact global metrics on sampled updates",
                "replicas": group.replicas,
                "batch_size": batch_size,
                "learner_batches": partitioning.configured_sizes(
                    batch_size, group.replicas
                ),
                "sampling": {"natural": 0.5, "focused": 0.5},
                "initial_exposures": 0,
                "initial_steps": 0,
                "pass_seeds": [args.seed + p for p in range(passes)],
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
                "cycle_exposures": positions,
                "pass_exposures": positions / intervals,
                "matches_per_cycle": intervals,
                "expected_exposures": total,
                "learning_rates": {args.stage: LEARNING_RATES[args.stage]},
                "warmup_steps": WARMUP_STEPS,
                "loss_coefficients": {
                    "policy_ce": 1,
                    "match_settlement_and_beliefs": auxiliary.BELIEF_WEIGHT,
                    "human_settlement_completion_and_route": 0,
                    "human_current_beliefs": auxiliary.BELIEF_WEIGHT,
                    "candidate_regression": (
                        imitation.REGRESSION_WEIGHT if weighted else 0
                    ),
                    "match_conditional_q_mse": auxiliary.Q_MSE_WEIGHT,
                    "human_conditional_q_mse": 0,
                    "paired_q_loss": imitation.PAIR_WEIGHT,
                },
                "match_learning": dict(
                    first_fit_pass=2 if args.post_match else 1,
                    optimizer="separate AdamW",
                    policy="no policy loss",
                    learning_rate=imitation.MATCH_LEARNING_RATE,
                    warmup_steps=WARMUP_STEPS,
                    sampling="All identifiable choices from all four seats",
                    seeds=[
                        args.seed + 1_000_000 + p * group.replicas
                        for p in range(passes)
                    ],
                ),
                "accuracy_sampling": "natural stream only",
            },
        )
    del summary
    started = time.monotonic()
    exposures = 0
    trained = 0
    replayed = 0
    match_critic = 0
    steps = 0
    match_steps = 0
    current_pass = 1

    throughput = reporting.Throughput()

    def report(stage, metrics):
        elapsed = time.monotonic() - started - group.paused_seconds
        metrics = {
            **metrics,
            **throughput.update(exposures, elapsed, total),
        }
        status = {
            "stage": stage,
            "pass": current_pass,
            "passes": passes,
            "exposures": exposures,
            "reporting_positions": exposures,
            "actor_exposures": trained - replayed,
            "replay_exposures": replayed,
            "critic_exposures": match_critic,
            "q_exposures": match_critic,
            "steps": steps,
            "match_steps": match_steps,
            "elapsed_seconds": elapsed,
            "throughput_warmup_complete": (steps >= WARMUP_STEPS + 128),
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

    group.bind_imitation(learner, batch_size, diagnostics_interval=32)
    if group.chief:
        report(args.stage, {})
    complete = True
    for current_pass in range(1, passes + 1):
        stripe = (current_pass - 1) % intervals if weighted else None
        end = positions * current_pass // intervals
        budget = end - exposures
        teacher = f"teacher-{current_pass}.weights.h5"
        if current_pass > 1 or not args.post_match:
            replay = replay_for_pass(
                root, args.replay, args.queued_replay, current_pass
            )
            if not await_replay(group, root, replay):
                complete = False
                break
            fit = match_learning.fit(
                exposure_budget=budget,
                path=replay,
                group=group,
                root=root,
                predict=match_predict,
                learner=learner,
                batch_size=batch_size,
                seed=args.seed
                + 1_000_000
                + (current_pass - 1) * group.replicas,
                warmup_steps=WARMUP_STEPS,
            )
            if fit is None:
                complete = False
                break
            replayed += fit["rows"]
            trained += fit["rows"]
            exposures += fit["rows"]
            match_steps += fit["steps"]
            match_critic += fit["critic"]
            if group.chief:
                reporting.write_metrics(
                    root,
                    stage="match_learning",
                    step=exposures,
                    metrics={
                        **fit["means"],
                        **{
                            k: fit[k]
                            for k in (
                                "rows",
                                "pairs",
                                "critic",
                                "seconds",
                                "scan_seconds",
                            )
                        },
                    },
                    **{"pass": current_pass},
                )
                print("Match fit", current_pass, fit, flush=True)
        if group.chief:
            recorded_data.save_weights(network, root / teacher)
        throughput = reporting.Throughput()
        group.barrier()
        if weighted:
            q_boost.refresh(teacher_net, network)
        remaining = end - exposures
        if group.chief:
            monitor.write_json(
                root / f"trace-{current_pass}.json",
                {
                    "pass": current_pass,
                    "pass_exposures": budget,
                    "human_exposures": remaining,
                    "critic": teacher,
                    "frozen_imitation_gaps": weighted,
                    "mode": "on_demand",
                    "archive": (
                        replay.stem
                        if current_pass > 1 or not args.post_match
                        else None
                    ),
                },
            )
        batches = recorded_data.input_batches(
            data=args.data,
            group=group,
            batch_size=batch_size,
            seed=args.seed + current_pass - 1,
            exposure_budget=remaining,
            stripe=stripe,
        )
        contexts.callback(batches.close)
        group.barrier()
        batch_requested = time.monotonic()
        for batch in batches:
            input_seconds = time.monotonic() - batch_requested
            update = human_update(batch, predict)
            learner.optimizer.learning_rate.assign(
                LEARNING_RATES[args.stage]
                * min((steps + 1) / WARMUP_STEPS, 1.0)
            )
            timings = {} if group.chief else None
            metrics = group.update("imitation", update, root, timings=timings)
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
        contexts.close()
        if not complete:
            break
        assert exposures == end
        del batches, batch, update
        gc.collect()
        if group.chief:
            recorded_data.save_weights(
                network, root / f"pass-{current_pass}.weights.h5"
            )
        if args.queued_replay:
            # The evaluator releases exactly one checkpoint ahead, or drains
            # the final score. Waiting ranks still honor pause and stop.
            credit = root / f"advance-{current_pass}.json"
            if not await_replay(group, root, credit):
                complete = False
                break
    if complete and not weighted:
        complete = await_replay(group, root, root / f"replay-{PASSES}.gz")
    group.barrier()
    if complete:
        assert exposures == total
    if group.chief:
        recorded_data.save_weights(network, root / "latest.weights.h5")
        if complete:
            recorded_data.save_weights(network, root / "final.weights.h5")
            monitor.write_json(
                root / "training-complete.json",
                {
                    "weights": str(root / "final.weights.h5"),
                    "passes": passes,
                    "exposures": exposures,
                    "steps": steps,
                },
            )
            report("complete", {})
        else:
            report("stopped", {})
    group.barrier()
    if not complete:
        print("Recorded training stopped cooperatively", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "output"):
        parser.add_argument("--" + name, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay")
    parser.add_argument(
        "--queued-replay",
        help="Second scored archive for pipelined weighted training",
    )
    source.add_argument(
        "--post-match",
        action="store_true",
        help="Initial weights already include the parent match fit",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--stage", choices=("unweighted", "weighted"), required=True
    )
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument(
        "--eligible-positions",
        type=int,
        help="Eligible rows per full cycle, including match exposures",
    )
    args = parser.parse_args()
    if args.queued_replay and (args.post_match or args.stage != "weighted"):
        parser.error("--queued-replay requires --replay and weighted training")
    if args.post_match and args.stage != "weighted":
        parser.error("--post-match requires weighted imitation")
    with contextlib.ExitStack() as contexts:
        run(args, contexts)


if __name__ == "__main__":
    main()
