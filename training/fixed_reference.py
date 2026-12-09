"""Score immutable policies with their own frozen replay feature producer."""

import hashlib
import importlib.util
import itertools
import json
import pathlib

import numpy

from log_dataset import call_states


def native_module(directory):
    source = (
        pathlib.Path(directory).resolve(strict=True).parent
        / "source/log_dataset/_native_collection.so"
    )
    spec = importlib.util.spec_from_file_location(
        "fixed_reference._native_collection", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FeatureProducer:
    """CPU-only incremental replay using the immutable policy's producer."""

    def __init__(self, directory, fields):
        self.native = native_module(directory)
        fields = {
            name: self.native.INPUTS[name]
            for name in (*fields, "decision_phase")
        }
        self.dtype = numpy.dtype(
            [
                (name, spec["dtype"], tuple(spec["shape"]))
                for name, spec in fields.items()
            ]
        )

    def stream(self):
        """Create independent replay state for one collector trajectory."""
        replays = {}
        cursors = {}

        def features(request, collector):
            phases = numpy.frombuffer(
                request["features"], call_states.ROW_DTYPE
            )["decision_phase"]
            packed = []
            for game, seat, end, phase in zip(
                request["game"], request["seat"], request["event"], phases
            ):
                if game not in replays:
                    replays[game] = self.native.FeatureReplay()
                    cursors[game] = 0
                if end != cursors[game]:
                    replays[game].apply(
                        collector.log_slice(game, cursors[game], end)
                    )
                    cursors[game] = end
                row = replays[game].pack(int(seat), int(phase))
                packed.append(b"".join(map(row.__getitem__, self.dtype.names)))
            return numpy.frombuffer(b"".join(packed), self.dtype)

        return features


class Policy:
    """Batch exact frozen features at inclusive MJAI event positions."""

    def __init__(self, directory, batch_size=64):
        import tensorflow as tf

        from log_dataset import training_data

        directory = pathlib.Path(directory).resolve(strict=True)
        source = directory.parent / "source/log_dataset/_native_collection.so"
        self.native = native_module(directory)
        self.module = tf.saved_model.load(str(directory))
        self.policy = self.module.signatures["policy"]
        self.outputs = self.policy.structured_outputs
        self.batch_size = batch_size
        self.fields = {
            name: self.native.INPUTS[name]
            for name in self.policy.structured_input_signature[1]
        }
        self.packing = training_data.PackedBatch(
            self.policy.structured_input_signature[1]
        )
        self.packed_policy = tf.function(
            lambda inputs: self.policy(**self.packing.unpack(inputs)),
            reduce_retracing=True,
        )
        self.provenance = {
            "files_sha256": {
                str(path.relative_to(directory.parent)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in [
                    source,
                    *sorted(
                        path for path in directory.rglob("*") if path.is_file()
                    ),
                ]
            },
        }

    def predict_features(self, features):
        """Score frozen-producer arrays, padding only the final GPU batch."""
        return self.predict_packed(
            self.packing.pack_numpy(
                {name: features[name] for name in self.fields}
            )
        )

    def predict_packed(self, packed):
        """Score losslessly packed CPU features with fixed GPU batch sizes."""
        count = len(next(iter(packed.values())))
        output = {
            name: numpy.empty(
                (count, *spec.shape[1:]), spec.dtype.as_numpy_dtype
            )
            for name, spec in self.outputs.items()
        }
        for begin in range(0, count, self.batch_size):
            selected = numpy.minimum(
                numpy.arange(begin, begin + self.batch_size), count - 1
            )
            scores = self.packed_policy(
                {name: values[selected] for name, values in packed.items()}
            )
            end = min(begin + self.batch_size, count)
            for name, values in scores.items():
                output[name][begin:end] = values.numpy()[: end - begin]
        return output

    def predict(self, events, requests):
        """Return five policy heads in the original request order.

        Each request is (last applied event index, actor, decision phase).
        Replay stays inside the selected artifact's native implementation;
        compact learner features never substitute for frozen model inputs.
        """
        return self._predict_many([(events, requests)])

    def _predict_many(self, items):
        items = [
            (events, numpy.asarray(requests, dtype=numpy.int64).reshape(-1, 3))
            for events, requests in items
        ]
        output = {
            name: numpy.empty(
                (sum(len(requests) for _, requests in items), *spec.shape[1:]),
                spec.dtype.as_numpy_dtype,
            )
            for name, spec in self.outputs.items()
        }

        def rows():
            offset = 0
            for events, requests in items:
                replay = self.native.FeatureReplay()
                cursor = 0
                for position in numpy.argsort(requests[:, 0], kind="stable"):
                    event, seat, phase = requests[position]
                    replay.apply(json.dumps(events[cursor : event + 1]))
                    cursor = int(event) + 1
                    yield offset + position, replay.pack(int(seat), int(phase))
                offset += len(requests)

        for batch in itertools.batched(rows(), self.batch_size):
            selected = numpy.asarray([position for position, _ in batch])
            scores = self.predict_features(
                {
                    name: numpy.stack(
                        [
                            numpy.frombuffer(buffers[name], spec["dtype"])
                            .reshape(spec["shape"])
                            .copy()
                            for _, buffers in batch
                        ]
                    )
                    for name, spec in self.fields.items()
                }
            )
            for name, values in scores.items():
                output[name][selected] = values
        return output

    def distribution(self, events, requests, heads, legal):
        """Return masked, selected-head log probabilities for learner rows."""
        from model import actor

        return actor.distribution(
            self.predict(events, requests), heads, legal
        ).numpy()

    def distribution_many(self, items):
        """Score (events, requests, heads, legal) items in concatenated order."""
        items = list(items)
        from model import actor

        return actor.distribution(
            self._predict_many(
                (events, requests) for events, requests, _, _ in items
            ),
            numpy.concatenate([heads for _, _, heads, _ in items]),
            numpy.concatenate([legal for _, _, _, legal in items]),
        ).numpy()
