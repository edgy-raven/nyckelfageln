"""Persistent CPU continuations sharing ready-request policy inference."""

import itertools
import multiprocessing
import multiprocessing.connection
import os
import sys

import numpy

from log_dataset import _native_collection, call_states
from training import fixed_reference, self_play

WORKERS = 4


def concatenate_reference(batches):
    """Join records that share the frozen producer's exact field layout."""
    return numpy.frombuffer(b"".join(batches), dtype=batches[0].dtype)


def work(connection, max_active, reference, task):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if task is not None or "tensorflow" in sys.modules:
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    producer = (
        None
        if reference is None
        else fixed_reference.FeatureProducer(*reference)
    )

    def request(kind, value):
        connection.send((kind, value))
        return connection.recv()

    def predict(features):
        return request("features", features)

    def streams(jobs):
        for job in jobs:
            root = _native_collection.NativeRoot.loads(job["root"])
            for action, seed in zip(job["actions"], job["wall_seeds"]):
                yield self_play.root_continuation(
                    root=root,
                    action=action,
                    seed=seed,
                    root_only=True,
                    root_affinity=job["affinity"],
                    policy_features=(
                        None if producer is None else producer.stream()
                    ),
                )

    connection.send(("ready", None))
    while (jobs := connection.recv()) is not None:
        connection.send(
            (
                "complete",
                (
                    task(jobs, predict, request)
                    if task is not None
                    else self_play.collect_streams(
                        predict,
                        streams(jobs),
                        max_active=max_active,
                        concatenate=(
                            call_states.concatenate
                            if producer is None
                            else concatenate_reference
                        ),
                    )
                ),
            )
        )
    connection.close()


class CollectionWorkers:
    """Advance groups on CPU; keep inference and output ordering in parent."""

    def __init__(self, workers=WORKERS, reference=None, streams=512, task=None):
        if workers <= 0 or streams < workers:
            raise ValueError("Collection needs at least one stream per worker")
        self.workers = workers
        self.reference = reference
        self.streams = streams
        self.task = task
        self.connections = []
        self.processes = []

    def __enter__(self):
        context = multiprocessing.get_context("spawn")
        for worker_ix in range(self.workers):
            parent, child = context.Pipe()
            process = context.Process(
                target=work,
                args=(
                    child,
                    self.streams // self.workers
                    + int(worker_ix < self.streams % self.workers),
                    self.reference,
                    self.task,
                ),
            )
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)
        for connection in self.connections:
            assert connection.recv()[0] == "ready"
        return self

    def __exit__(self, error_type, error, traceback):
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                if error_type is None:
                    connection.send(None)
                else:
                    process.terminate()
            connection.close()
        for process in self.processes:
            process.join()

    def collect(
        self, predict, jobs, *, root_evaluate=None, reference_policy=None
    ):
        import tensorflow as tf

        for connection, indices in zip(
            self.connections,
            numpy.array_split(numpy.arange(len(jobs)), self.workers),
        ):
            connection.send([jobs[index] for index in indices])
        pending = dict(enumerate(self.connections))
        results = {}
        while pending:
            requests = {}
            ready = multiprocessing.connection.wait(list(pending.values()))
            for index, connection in list(pending.items()):
                if connection not in ready:
                    continue
                kind, value = connection.recv()
                if kind == "complete":
                    results[index] = value
                    del pending[index]
                else:
                    requests.setdefault(kind, {})[index] = value
            for kind, values in requests.items():
                if kind == "reference":
                    outputs = reference_policy.distribution_many(
                        values.values()
                    )
                    counts = [len(item[1]) for item in values.values()]
                else:
                    assert kind in ("features", "q")
                    features = (
                        concatenate_reference
                        if kind == "features" and self.reference is not None
                        else call_states.concatenate
                    )(list(values.values()))
                    outputs = (
                        predict(features)
                        if kind == "features"
                        else root_evaluate(features)
                    )
                    counts = [
                        len(item["decision_phase"]) for item in values.values()
                    ]
                offset = 0
                for index, count in zip(values, counts):
                    pending[index].send(
                        tf.nest.map_structure(
                            lambda value: value[offset : offset + count],
                            outputs,
                        )
                    )
                    offset += count
        return list(
            itertools.chain.from_iterable(
                results[index] for index in range(self.workers)
            )
        )
