"""Persistent SSH collection with simulation and reference inference together."""

import argparse
import pickle
import shlex
import subprocess
import sys


class RemoteCollection:
    """One learner owns one remote reference and continuation worker pool."""

    def __init__(self, config, rank, streams, batch_size):
        self.config = config
        self.rank = rank
        self.streams = streams
        self.batch_size = batch_size

    def __enter__(self):
        command = [
            "env",
            *[
                f"{name}={value}"
                for name, value in self.config["environment"].items()
            ],
            "PYTHONPATH=" + self.config["source"],
            "CUDA_VISIBLE_DEVICES="
            + self.config["devices"][self.rank % len(self.config["devices"])],
            "PYTHONDONTWRITEBYTECODE=1",
            "OMP_NUM_THREADS=1",
            "OPENBLAS_NUM_THREADS=1",
            self.config["python"],
            "-u",
            "-m",
            "training.remote_collection",
            "--reference",
            self.config["reference"],
            "--streams",
            str(self.streams),
            "--batch-size",
            str(self.batch_size),
            "--workers",
            str(self.config["workers"]),
            "--memory-mb",
            str(self.config["memory_mb"]),
        ]
        self.process = subprocess.Popen(
            args=[
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=10",
                "-o",
                "ServerAliveCountMax=3",
                self.config["host"],
                shlex.join(command),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            self.provenance = pickle.load(self.process.stdout)
            assert (
                self.provenance["files_sha256"]
                == self.config["reference_files_sha256"]
            )
        except (EOFError, AssertionError) as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type is None:
            pickle.dump(None, self.process.stdin, protocol=5)
            self.process.stdin.flush()
        else:
            self.process.terminate()
        self.process.stdin.close()
        self.process.stdout.close()
        code = self.process.wait(timeout=30)
        if error_type is None and code:
            raise subprocess.CalledProcessError(code, self.process.args)

    def request(self, kind, value):
        pickle.dump((kind, value), self.process.stdin, protocol=5)
        self.process.stdin.flush()
        return pickle.load(self.process.stdout)

    def collect(self, predict, jobs):
        return self.request("collect", jobs)

    def distribution_many(self, items):
        return self.request("reference", list(items))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--streams", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--memory-mb", type=int, required=True)
    args = parser.parse_args()

    import tensorflow as tf

    tf.config.set_logical_device_configuration(
        tf.config.list_physical_devices("GPU")[0],
        [tf.config.LogicalDeviceConfiguration(memory_limit=args.memory_mb)],
    )
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from training import collection_workers, fixed_reference

    reference = fixed_reference.Policy(args.reference, args.batch_size)
    with collection_workers.CollectionWorkers(
        reference=(args.reference, tuple(reference.fields)),
        streams=args.streams,
        workers=args.workers,
    ) as workers:
        pickle.dump(reference.provenance, sys.stdout.buffer, protocol=5)
        sys.stdout.buffer.flush()
        while (request := pickle.load(sys.stdin.buffer)) is not None:
            kind, value = request
            if kind == "collect":
                result = workers.collect(reference.predict_features, value)
            else:
                assert kind == "reference", kind
                result = reference.distribution_many(value)
            pickle.dump(result, sys.stdout.buffer, protocol=5)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    run()
