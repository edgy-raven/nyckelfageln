"""Persistent synchronized learner replicas with one global row budget."""

import functools
import json
import os
import time

import tensorflow as tf

from log_dataset import call_states
from training import monitor, partitioning, restoration


class LearnerGroup:
    """One process per GPU; chief owns checkpoints and aggregate reporting."""

    def __init__(self):
        self.chief = True
        self.rank = 0
        self.paused_seconds = 0.0
        if "TF_CONFIG" in os.environ:
            self.rank = json.loads(os.environ["TF_CONFIG"])["task"]["index"]
            self.chief = self.rank == 0
            self.strategy = tf.distribute.MultiWorkerMirroredStrategy(
                communication_options=(
                    tf.distribute.experimental.CommunicationOptions(
                        implementation="NCCL"
                    )
                )
            )
        else:
            self.strategy = tf.distribute.get_strategy()

        @tf.function
        def synchronize(value):
            values = self.strategy.run(
                lambda: tf.distribute.get_replica_context().all_reduce(
                    tf.distribute.ReduceOp.SUM, tf.cast(value, tf.float64)
                )
            )
            # GPU collectives require floating-point inputs. Float64 keeps
            # the integer stop flags and row counts exact during reduction.
            return tf.cast(
                self.strategy.experimental_local_results(values)[0], tf.int32
            )

        self.sum_counts = synchronize

        @tf.function(input_signature=[tf.TensorSpec([], tf.int32)])
        def maximum(value):
            values = self.strategy.run(
                lambda: tf.reduce_max(
                    tf.distribute.get_replica_context().all_gather(
                        tf.cast(value[None], tf.float32), axis=0
                    )
                )
            )
            return tf.cast(
                self.strategy.experimental_local_results(values)[0], tf.int32
            )

        self.maximum = maximum

    @property
    def replicas(self):
        return self.strategy.num_replicas_in_sync

    def barrier(self):
        self.sum_counts(tf.zeros(2, tf.int32)).numpy()

    def bind_imitation(self, learner, batch_size, diagnostics_interval=32):
        self.packing = learner.feature_packing
        self._pack = tf.function(
            lambda features: call_states.pack(features, self.packing),
            input_signature=[call_states.input_specs(prepared=True)],
        )

        sizes = partitioning.configured_sizes(batch_size, self.replicas)
        learner.gather_size = max(sizes) if sizes else None
        operation = learner.update.python_function
        self._updates = {
            "imitation": self._make_update(operation),
            "match": self._make_update(operation),
            "imitation-fast": self._make_update(
                functools.partial(operation, diagnostics=False)
            ),
        }
        self.diagnostics_interval = diagnostics_interval
        self.diagnostic_steps = 0

    def _make_update(self, operation):
        def step(batch, valid):
            features = call_states.unpack(batch["features"], self.packing)
            return operation({**batch, "features": features}, valid)

        @tf.function(reduce_retracing=True)
        def update(batch, valid):
            metrics = self.strategy.run(step, args=(batch, valid))
            names = tuple(metrics)
            packed = self.strategy.run(
                lambda values: tf.stack([values[name] for name in names]),
                args=(metrics,),
            )
            # Trainers already reduce masked statistics and gradients globally.
            # Re-reducing identical metrics adds another collective per update.
            values = self.strategy.experimental_local_results(packed)[0]
            return dict(zip(names, tf.unstack(values)))

        return update

    def control(self, root, local_count):
        """Poll cooperatively during both inference scans and updates."""
        with tf.device("/CPU:0"):
            control = tf.stack(
                [
                    int(self.chief and (root / "STOP").exists()),
                    int(self.chief and (root / "PAUSE").exists()),
                    local_count,
                ]
            )
        if self.replicas > 1:
            control = self.sum_counts(control)
        stopped, paused, trained = control.numpy()
        if paused and not stopped:
            started = time.monotonic()
            if self.chief:
                monitor.write_json(
                    root / "pause.json",
                    {
                        "paused": True,
                        "updated_at": time.time(),
                        "paused_seconds": self.paused_seconds,
                    },
                )
            while paused and not stopped:
                time.sleep(1)
                control = tf.constant(
                    [
                        int(self.chief and (root / "STOP").exists()),
                        int(self.chief and (root / "PAUSE").exists()),
                        0,
                    ],
                    tf.int32,
                )
                if self.replicas > 1:
                    control = self.sum_counts(control)
                stopped, paused, _ = control.numpy()
            self.paused_seconds += time.monotonic() - started
            if self.chief:
                monitor.write_json(
                    root / "pause.json",
                    {
                        "paused": False,
                        "updated_at": time.time(),
                        "paused_seconds": self.paused_seconds,
                    },
                )
        return stopped, trained

    def update(self, update, batch, root, *, timings=None):
        """Coordinate pause/stop requests before starting an optimizer step."""
        started = time.monotonic()
        with tf.device("/CPU:0"):
            valid = restoration.trainable_decisions(
                batch["features"], batch["head"], batch["legal"]
            ) & (tf.range(tf.size(batch["head"])) < batch["local_count"])
        stopped, trained = self.control(
            root, tf.reduce_sum(tf.cast(valid, tf.int32))
        )
        if stopped:
            return None
        if not trained:
            # Skip both Adam moments and decoupled weight decay. Every rank
            # takes this branch together, including ranks with only padding.
            return {"trained_positions": 0}
        pack_started = time.monotonic()
        with tf.device("/CPU:0"):
            rows = {
                "features": self._pack(
                    call_states.with_completion(batch["features"])
                ),
                **{
                    name: tf.nest.map_structure(tf.convert_to_tensor, values)
                    for name, values in batch.items()
                    if name not in ("features", "local_count", "global_count")
                },
            }
            rows, valid = (
                self.strategy.experimental_distribute_values_from_function(
                    lambda ctx: (rows, valid)
                )
            )
        graph_started = time.monotonic()
        if update == "imitation" and self.diagnostics_interval > 1:
            self.diagnostic_steps += 1
            if (
                self.diagnostic_steps != 1
                and self.diagnostic_steps % self.diagnostics_interval
            ):
                update = "imitation-fast"
        metrics = self._updates[update](rows, valid)
        # One device-to-host transfer instead of one scalar read per metric.
        values = tf.stack(list(metrics.values())).numpy()
        if timings is not None:
            timings.update(
                control_seconds=pack_started - started,
                packing_seconds=graph_started - pack_started,
                graph_seconds=time.monotonic() - graph_started,
            )
        return {
            **dict(zip(metrics, values)),
            "trained_positions": int(trained),
        }
