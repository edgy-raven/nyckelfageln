"""Measure warmed supervised training including live focused input sampling."""

import argparse
import contextlib
import json
import os
import pathlib
import time

import numpy as np
import tensorflow as tf

from training import (
    distributed,
    match_learning,
    q_boost,
    recorded,
    recorded_data,
)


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
        frozen = args.mode == "weighted"
        learner, teacher, match_predict = recorded.build_learner(
            args.initial, features, frozen
        )
    group.bind_imitation(learner, args.batch_size, diagnostics_interval=32)
    output = pathlib.Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    limit = args.trace_shards
    net = learner.network
    q_weights = [
        w
        for layer in (net.actor.q_move, net.critic.q_head, net.critic.q_fusion)
        for w in layer.trainable_variables
    ]
    initial_q = [w.numpy() for w in q_weights]
    fit = match_learning.fit(
        path=pathlib.Path(args.replay),
        group=group,
        root=output,
        predict=match_predict,
        learner=learner,
        batch_size=args.batch_size,
        seed=args.seed + 1_000_000,
        warmup_steps=recorded.WARMUP_STEPS,
    )
    print("Match fit", fit, flush=True)
    fitted_q = [w.numpy() for w in q_weights]
    assert any(not np.array_equal(a, b) for a, b in zip(initial_q, fitted_q))
    scoring = {id(w) for w in learner.human_variables}
    protected = [(w, w.numpy()) for w in net.weights if id(w) not in scoring]
    actor = net.actor.policy
    probes = [
        net.actor.current.tile,
        actor.get_layer("final_scores").kernel,
        actor.get_layer("policy_evidence").kernel,
        actor.get_layer("actor_refinement").layers[-1].kernel,
        actor.get_layer("actor_refinement_1").layers[-1].kernel,
    ]
    initial = [w.numpy() for w in probes]
    # The gate retains a small reference scan to check sampled labels.
    predict = q_boost.predictor(net, teacher)
    if frozen:
        q_boost.refresh(teacher, net)
    sampled_teacher = q_boost.sampled_teacher(teacher) if frozen else None
    scan_start = time.monotonic()
    corrections = q_boost.scan(
        data=args.data,
        batch_size=args.batch_size,
        group=group,
        root=output,
        predict=predict,
        weighted=frozen,
        shard_limit=limit,
    )
    assert np.any(corrections.values)
    scan_seconds = time.monotonic() - scan_start
    samples = []
    with contextlib.ExitStack() as contexts:
        batches = recorded_data.input_batches(
            data=args.data,
            group=group,
            batch_size=args.batch_size,
            seed=args.seed,
            shard_limit=limit,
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
            update = recorded.human_update(batch, sampled_teacher)
            if frozen and step in (0, args.warmup - 1):
                count = int(batch["local_count"])
                _, reference = corrections.lookup(batch["metadata"], count)
                diff = update["frozen"].numpy()[:count, :2] - reference[:count]
                assert np.isfinite(diff).all() and np.mean(abs(diff)) < 0.001
            sampled = time.monotonic()
            metrics = group.update("imitation", update, output)
            elapsed = time.monotonic() - started
            assert all(np.isfinite(v).all() for v in metrics.values())
            sample = dict(
                step=step,
                replay_fraction=float(metrics.get("replay_fraction", 0)),
                paired_q_loss=float(metrics.get("paired_q_loss", 0)),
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
    for w, value in zip(q_weights, fitted_q):
        np.testing.assert_array_equal(w.numpy(), value)
    for w, value in protected:
        np.testing.assert_array_equal(w.numpy(), value, err_msg=w.path)
    for w, value in zip(probes, initial, strict=True):
        assert not np.array_equal(w.numpy(), value), w.path
    result = dict(
        frozen_q_tensors=len(q_weights),
        protected_tensors=len(protected),
        scoring_tensors=len(scoring),
        mode=args.mode,
        seed=args.seed,
        warmup=args.warmup,
        diagnostics_interval=group.diagnostics_interval,
        batch_size=args.batch_size,
        replicas=group.replicas,
        rank=group.rank,
        samples=samples,
        match=fit,
        scan_seconds=scan_seconds,
        frozen=frozen,
        trace_eligible=corrections.size,
        trace_censored=corrections.censored,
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
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "panel", "replay", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--mode", choices=("unweighted", "weighted"), required=True
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--trace-shards", type=int, default=8)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2251200)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    group = run(parser.parse_args())
    # All sampler contexts and result files are closed. Keep every rank
    # alive until its peers have written their receipts, then avoid racing
    # TensorFlow heartbeat loss against NCCL teardown at interpreter exit.
    group.barrier()


if __name__ == "__main__":
    main()
    os._exit(0)
