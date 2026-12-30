"""Materialize public threat flags in shard order beside the main corpus."""

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import time

import numpy
import tensorflow as tf

from log_dataset import focus_sampling, records

FIELDS = (
    "meld_type",
    "meld_tiles",
    "riichi_state",
    "opponent_discard_count",
    "seat_wind",
    "prevailing_wind",
    "dora_multiplicity",
    "river_pre_tile_id",
    "river_pre_valid",
    "river_post_tile_id",
    "river_post_valid",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@tf.function(input_signature=[tf.TensorSpec([None], tf.string)])
def flags(raw):
    wire = tf.io.parse_example(
        raw,
        {
            "feature/" + name: tf.io.FixedLenFeature([], tf.string)
            for name in FIELDS
        },
    )
    features = {}
    for name in FIELDS:
        key = "feature/" + name
        schema = records.FIELDS[key]
        dtype = tf.as_dtype(schema["dtype"])
        if name == "opponent_discard_count":
            data = tf.io.decode_raw(wire[key], tf.uint8, fixed_length=3)
            packed = tf.reduce_sum(
                tf.bitwise.left_shift(tf.cast(data, tf.int32), [0, 8, 16]),
                axis=-1,
            )
            data = tf.bitwise.right_shift(packed[:, None], [0, 6, 12, 18]) & 63
        else:
            data = tf.io.decode_raw(
                wire[key],
                dtype,
                fixed_length=int(numpy.prod(schema["shape"])) * dtype.size,
            )
        features[name] = tf.reshape(data, [-1, *schema["shape"]])
    return features


def write_shard(path, output, source):
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    stream = (
        tf.data.TFRecordDataset(str(path), compression_type="GZIP")
        .batch(4096)
        .with_options(options)
    )
    destination = output / path.name.replace(".tfrecord.gz", ".threat.bin")
    temporary = destination.with_suffix(".partial")
    count = threats = 0
    with temporary.open("wb") as file:
        for raw in stream:
            features = {name: data.numpy() for name, data in flags(raw).items()}
            result = focus_sampling.any_visible_threat_batch(features)
            if count == 0:
                for row in range(min(8, len(result))):
                    assert result[row] == focus_sampling.any_visible_threat(
                        {name: value[row] for name, value in features.items()}
                    ), (path, row)
            file.write(result.astype(numpy.uint8).tobytes())
            count += len(result)
            threats += int(result.sum())
    assert count == source["records"], (path, count)
    assert digest(path) == source["source_sha256"], path
    temporary.replace(destination)
    return {
        "source": path.name,
        "source_sha256": source["source_sha256"],
        "path": destination.name,
        "sha256": digest(destination),
        "records": count,
        "threats": threats,
    }


def run(data, boundary, output, workers):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    summary_hash = digest(data / "dataset_summary.json")
    manifest = json.loads(boundary.read_text())
    assert manifest["dataset_summary_sha256"] == summary_hash
    flags.get_concrete_function()
    sources = manifest["files"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        files = []
        jobs = [
            pool.submit(
                write_shard,
                data / row["path"].replace(".boundary.bin", ".tfrecord.gz"),
                output,
                row,
            )
            for row in sources
        ]
        for job in concurrent.futures.as_completed(jobs):
            files.append(job.result())
            if len(files) % 200 == 0:
                print(
                    len(files),
                    len(jobs),
                    time.monotonic() - started,
                    flush=True,
                )
    files.sort(key=lambda row: row["source"])
    receipt = {
        "version": 1,
        "dataset_summary_sha256": summary_hash,
        "source_inventory_sha256": digest(boundary),
        "predicate_sha256": digest(pathlib.Path(focus_sampling.__file__)),
        "builder_sha256": digest(pathlib.Path(__file__)),
        "records": sum(row["records"] for row in files),
        "threats": sum(row["threats"] for row in files),
        "elapsed_seconds": time.monotonic() - started,
        "files": files,
    }
    temporary = output / "complete.partial"
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(output / "complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "boundary", "output"):
        parser.add_argument("--" + name, required=True, type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=8)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
