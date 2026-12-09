"""Current-Q expert passes fit policy, critic and beliefs."""

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import pathlib
import sys
import time

import tensorflow as tf

from log_dataset import (
    _native_collection,
    records,
    root_states,
    sakigiri_witnesses,
    scoring,
)
from model import actions, critic, export
from training import (
    auxiliary,
    collection_workers,
    fixed_reference,
    human_sampling,
    imitation,
    imitation_rollouts,
    monitor,
    remote_collection,
    reporting,
    restoration,
    root_selection,
    self_play,
)
from training.corrections import distributed
from training.corrections import trainer as mmd_trainer

PASSES = 5
COLLECTION_INTERVAL = 64
COLLECTION_STREAMS = 2048
REFERENCE_BATCH_SIZE = 512


def decode_records(raw):
    parsed = tf.io.parse_example(
        raw,
        {
            **records.parse_fields(),
            records.REFERENCE_ACTION_FIELD: tf.io.FixedLenFeature(
                [], tf.string
            ),
        },
    )
    features, labels = records.decode_batch(parsed)
    head, expert, legal = restoration.policy_choices(features, labels)
    reference = records.reference_choices(parsed)
    return {
        "features": features,
        "head": head,
        "expert": expert,
        "reference_choice": reference,
        "legal": legal,
        "chosen": critic.chosen_actions(features, labels),
        "ending_kind": labels["round_end_kind"],
        "ending_source": labels["round_end_source"],
        "ending_tenpai": labels["round_end_tenpai"],
        "payment_points": tf.gather(
            tf.reshape(labels["terminal_payment"], [-1, 64]),
            [
                kind * 16 + payer * 4 + winner
                for kind, payer, winner in scoring.CELLS
            ],
            axis=1,
        ),
        "reference_action": critic.chosen_actions(
            features,
            {
                name: tf.where(labels[name] >= 0, reference, -1)
                for name in actions.TRAIN_POLICY_HEADS
            },
        ),
        "labels": {name: labels[name] for name in auxiliary.LABELS},
    }


def input_batches(*, data, group, batch_size, seed, source, score):
    """Equal natural and live collector-focused exposures per learner."""
    return human_sampling.batches(
        data=data,
        group=group,
        batch_size=batch_size,
        seed=seed,
        decode=decode_records,
        source=source,
        score=score,
    )


def save_weights(network, path):
    pending = path.with_name("pending." + path.name)
    network.save_weights(pending)
    pending.replace(path)


def fit(args, contexts):  # noqa: C901 — executable outline for initialization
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
    rollout_batch_size = (
        args.rollout_batch_size
        if args.rollout_batch_size is not None
        else 512 * group.replicas
    )
    if min(batch_size, rollout_batch_size) < group.replicas:
        raise ValueError("Each batch must cover every replica")
    root = pathlib.Path(args.output).resolve()
    if group.chief:
        root.mkdir(parents=True, exist_ok=False)
    with group.strategy.scope():
        features = self_play.initial_features(args.seed)
        network = export.load_network(args.initial, features)
        mirror = export.load_network(args.initial, features).actor
        mirror.trainable = False
    if args.collection_remote:
        reference_policy = workers = contexts.enter_context(
            remote_collection.RemoteCollection(
                config=json.loads(
                    pathlib.Path(args.collection_remote).read_text()
                ),
                rank=group.rank,
                streams=COLLECTION_STREAMS,
                batch_size=REFERENCE_BATCH_SIZE,
            )
        )
        predict = None
    else:
        reference_policy = fixed_reference.Policy(
            args.reference, batch_size=REFERENCE_BATCH_SIZE
        )
        workers = contexts.enter_context(
            collection_workers.CollectionWorkers(
                reference=(args.reference, tuple(reference_policy.fields)),
                streams=COLLECTION_STREAMS,
            )
        )
        predict = reference_policy.predict_features
    collector = contexts.enter_context(
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
    )
    summary_path = pathlib.Path(args.data) / "dataset_summary.json"
    summary = json.loads(summary_path.read_text())
    expected = sum(summary["partition_counts"][:7])
    prepared_roots = json.loads(
        (pathlib.Path(args.data) / "root-states/complete.json").read_text()
    )
    assert (
        prepared_roots["summary_sha256"]
        == hashlib.sha256(summary_path.read_bytes()).hexdigest()
    )
    assert prepared_roots["input_schema"] == _native_collection.INPUTS
    assert prepared_roots["limit_games"] is None
    assert prepared_roots["sakigiri"] == sakigiri_witnesses.DEFINITION
    source = contexts.enter_context(
        contextlib.closing(
            root_states.Store(pathlib.Path(args.data) / "root-states")
        )
    )
    score = root_selection.focus_scorer(network)
    if group.chief:
        save_weights(network, root / "initial.weights.h5")
        monitor.write_json(
            root / "plan.json",
            {
                **vars(args),
                "batch_size": batch_size,
                "rollout_batch_size": rollout_batch_size,
                "collection_streams": COLLECTION_STREAMS,
                "reference_batch_size": REFERENCE_BATCH_SIZE,
                "collection_interval_batches": COLLECTION_INTERVAL,
                "method": "q-weighted-expert-imitation",
                "supervised_head_dropout": 0.2,
                "passes": PASSES,
                "sampling": {
                    "natural": 0.5,
                    "focused": 0.5,
                },
                "focused_sampling": (
                    "equal category shares where available; "
                    "largest within-category Q gaps"
                ),
                "eligibility_scoring": (
                    "live policy and all legal action Qs "
                    "before each human update"
                ),
                "expert_accuracy_sampling": "natural stream only",
                "pass_exposures": expected,
                "imitation_rollouts": {
                    "categories": list(root_selection.CATEGORIES),
                    "positions": "unique focused human roots",
                    "targeted_root_fraction": 1.0,
                    "sakigiri": sakigiri_witnesses.DEFINITION,
                    "advancing_calls": "all legal advancing calls plus pass",
                    "continuations_per_action": 1,
                    "position_budget": (
                        f"{COLLECTION_INTERVAL}-batch "
                        "estimated simulated-decision target "
                        "equals human exposures"
                    ),
                    "budget_unit": (
                        "all requested decisions in every continuation"
                    ),
                    "candidate_shortlist_limit": 128,
                    "root_scoring": "live category action Q gaps",
                    "retained_comparators": [
                        "human",
                        "reference_policy",
                        "actor",
                    ],
                    "sampling": (
                        "equal category shares where available; "
                        "largest within-category Q gaps; "
                        "collected together every "
                        f"{COLLECTION_INTERVAL} batches"
                    ),
                    "overshoot": "finish started hands; no debt carryover",
                    "paired_walls": "one shared wall seed for all root actions",
                    "policy": "fixed reference after forced root action",
                    "continuation_policy": reference_policy.provenance,
                    "buffered_windows": 1,
                    "collection_interval_batches": (COLLECTION_INTERVAL),
                    "initial_decisions_per_continuation": 32,
                    "length_estimate": (
                        "latest consumed window decisions per continuation"
                    ),
                    "training": (
                        "critic then MMD actor one window behind; "
                        "drain at pass end"
                    ),
                    "mmd": {
                        "mirror_kl": 0.3,
                        "magnet_kl": 0.3,
                        "actor_constraints": 0.01,
                        "learning_rate": 1e-5,
                        "magnet": reference_policy.provenance,
                        "mirror": "learner immediately before MC critic fit",
                    },
                    "imitation_labels": "unchanged human actions",
                },
                "replicas": group.replicas,
                "expected_exposures": expected * PASSES,
                "initial_sha256": hashlib.sha256(
                    pathlib.Path(args.initial).read_bytes()
                ).hexdigest(),
                "dataset_sha256": hashlib.sha256(
                    summary_path.read_bytes()
                ).hexdigest(),
                "reference_policy": summary["preparation"]["mortal_policy"],
                "weighting_critic": "current-network-detached",
                "learning_rates": {"imitation": 1e-5},
                "beta_target": imitation.ESS_TARGET,
                "beta_bounds": [0.0001, 1.28],
                "raw_weight_cap": 20,
                "beta_calibration": "global-batch-highest-crossing",
                "q_loss_units": "J squared; fixed nats/J squared scale",
                "q_mse_to_nll": critic.Q_MSE_TO_NLL,
                "q_targets": "known payments with unique continuation J",
                "q_prediction": "direct head after outcome attention",
                "loss_coefficients": {
                    "imitation": {
                        "expert_ce": 1,
                        "each_auxiliary": 1,
                        "payment_nll": 0.5,
                        "q_mse": 0.5 * critic.Q_MSE_TO_NLL,
                        "nagashi_loss": 1,
                    },
                },
            },
        )
    started = time.monotonic()
    exposures = actor_exposures = critic_exposures = steps = 0
    reporting_positions = 0

    mc_human_positions = mc_decisions = mc_actor_exposures = 0

    def report(stage, metrics):
        status = {
            "stage": stage,
            "pass": expert_pass,
            "passes": PASSES,
            "exposures": exposures,
            "reporting_positions": reporting_positions,
            "actor_exposures": actor_exposures,
            "critic_exposures": critic_exposures,
            "steps": steps,
            "mc_human_positions": mc_human_positions,
            "mc_simulated_decisions": mc_decisions,
            "mc_actor_exposures": mc_actor_exposures,
            "elapsed_seconds": (
                time.monotonic() - started - group.paused_seconds
            ),
            "updated_at": time.time(),
            **metrics,
        }
        monitor.write_json(root / "status.json", status)
        with (root / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(status) + "\n")
        reporting.write_metrics(
            root,
            stage=stage,
            step=reporting_positions,
            metrics=metrics,
            **{"pass": expert_pass},
        )
        if steps and steps % 256 == 0:
            save_weights(network, root / "latest.weights.h5")

    complete = True

    def report_memory():
        monitor.write_json(
            root / f"memory-rank-{group.rank}.json",
            {
                **tf.config.experimental.get_memory_info("GPU:0"),
                "human_exposures": exposures,
                "simulated_decisions": mc_decisions,
                "updated_at": time.time(),
            },
        )

    def fit_pending(batch):
        nonlocal mc_human_positions, mc_decisions, mc_actor_exposures
        nonlocal actor_exposures, critic_exposures, steps, complete
        nonlocal reporting_positions
        nonlocal decisions_per_continuation
        wait_started = time.monotonic()
        rollout_rows, rollout_statistics = pending.result()
        wait_seconds = time.monotonic() - wait_started
        credited, spent, continuations = group.sum_counts(
            tf.constant(
                [
                    pending_target,
                    rollout_statistics["simulated_decisions"],
                    rollout_statistics["continuations"],
                ],
                tf.int32,
            )
        ).numpy()
        mc_human_positions += int(credited)
        mc_decisions += int(spent)
        if continuations:
            decisions_per_continuation = float(spent / continuations)
        mirror.set_weights(network.actor.get_weights())
        for update in ("imitation-rollout", "imitation-mmd"):
            for rollout_batch in imitation_rollouts.batches(
                rollout_rows, batch, group, rollout_batch_size
            ):
                metrics = group.update(update, rollout_batch, root)
                if metrics is None:
                    complete = False
                    break
                trained = int(metrics["trained_positions"])
                reporting_positions += trained
                if update == "imitation-rollout":
                    critic_exposures += trained
                else:
                    actor_exposures += trained
                    mc_actor_exposures += trained
                steps += bool(trained)
                if group.chief:
                    report(
                        update,
                        {name: float(value) for name, value in metrics.items()},
                    )
            if not complete:
                break
        if devices:
            report_memory()
        if group.chief:
            report(
                "imitation-collection",
                {
                    "collection_seconds": rollout_statistics[
                        "collection_seconds"
                    ],
                    "collection_wait_seconds": wait_seconds,
                },
            )

    for expert_pass in range(1, PASSES + 1):
        with group.strategy.scope():
            learner = imitation.ImitationTrainer(
                network=network,
                features=features,
                learning_rate=1e-5,
            )
            rollout_actor = mmd_trainer.MMDTrainer(
                network=network, mirror=mirror, learning_rate=1e-5
            )
        group.bind_expert(
            learner=learner,
            rollout_actor=rollout_actor,
            batch_size=batch_size,
        )
        if group.chief:
            report("imitation", {})
        batches = input_batches(
            data=args.data,
            group=group,
            batch_size=batch_size,
            seed=args.seed + expert_pass - 1,
            source=source,
            score=score,
        )
        group.barrier()
        decisions_per_continuation = 32.0
        pending = None
        pending_target = 0
        seeds = []
        decision_target = 0
        for batch_number, batch in enumerate(batches):
            root_seed = args.seed + exposures + group.rank * group.local_batch
            candidates = imitation_rollouts.candidate_rows(batch, root_seed)
            update = {
                name: value
                for name, value in batch.items()
                if name
                not in (
                    "metadata",
                    "focus_categories",
                    "focus_actions",
                    "focus_gaps",
                    "focus_assignment",
                )
            } | {"root_candidates": candidates}
            metrics = group.update("imitation", update, root)
            if metrics is None:
                complete = False
                break
            if metrics["trained_positions"]:
                seeds.extend(
                    imitation_rollouts.select_seeds(
                        batch=batch,
                        candidates=candidates,
                        scores=metrics.pop("root_scores"),
                        seed=root_seed,
                        decisions_per_continuation=decisions_per_continuation,
                        stop=root / "STOP",
                    )
                )
            exposures += int(batch["global_count"])
            reporting_positions += int(batch["global_count"])
            trained = int(metrics["trained_positions"])
            actor_exposures += trained
            critic_exposures += trained
            steps += bool(trained)
            if group.chief:
                report(
                    "imitation",
                    {name: float(value) for name, value in metrics.items()},
                )
            decision_target += int(batch["local_count"])
            if (
                batch_number + 1
            ) % COLLECTION_INTERVAL and exposures < expected * expert_pass:
                continue
            if pending is not None:
                fit_pending(batch)
                if not complete:
                    break
            pending_target = decision_target
            pending = collector.submit(
                imitation_rollouts.collect_window,
                data=args.data,
                workers=workers,
                seeds=seeds,
                reference_policy=reference_policy,
                decision_target=decision_target,
                predict=predict,
                packing=group.packing,
                directory=root
                / "imitation-rollouts"
                / f"pass-{expert_pass}"
                / "window-{:06d}-rank-{}".format(
                    batch_number // COLLECTION_INTERVAL, group.rank
                ),
                stop=root / "STOP",
            )
            seeds = []
            decision_target = 0
        if pending is not None:
            if complete:
                fit_pending(batch)
            else:
                pending.result()
        if not complete:
            break
        assert exposures == expected * expert_pass
        if group.chief:
            save_weights(network, root / f"pass-{expert_pass}.weights.h5")
            save_weights(network, root / "latest.weights.h5")
    group.barrier()
    if group.chief:
        save_weights(network, root / "latest.weights.h5")
        if complete:
            save_weights(network, root / "final.weights.h5")
            monitor.write_json(
                root / "training-complete.json",
                {
                    "weights": str(root / "final.weights.h5"),
                    "exposures": exposures,
                    "steps": steps,
                    "mc_human_positions": mc_human_positions,
                    "mc_simulated_decisions": mc_decisions,
                    "mc_actor_exposures": mc_actor_exposures,
                },
            )
        if complete:
            report("main-loop-ready", {})
        else:
            report("stopped", {})
    group.barrier()


def run(args):
    with contextlib.ExitStack() as contexts:
        fit(args, contexts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "reference", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--batch-size", type=int, help="Global human batch")
    parser.add_argument(
        "--rollout-batch-size", type=int, help="Global MC fitting batch"
    )
    parser.add_argument("--collection-remote")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    existing_output = pathlib.Path(args.output).exists()
    try:
        run(args)
    finally:
        path = pathlib.Path(args.output) / "status.json"
        if (
            not existing_output
            and sys.exception() is not None
            and (
                "TF_CONFIG" not in os.environ
                or json.loads(os.environ["TF_CONFIG"])["task"]["index"] == 0
            )
            and path.exists()
        ):
            status = json.loads(path.read_text())
            status.update(
                stage="failed",
                error=str(sys.exception()),
                updated_at=time.time(),
            )
            monitor.write_json(path, status)


if __name__ == "__main__":
    main()
