"""Read immutable corpus members directly from a consolidated SQLite file."""

import contextlib
import gzip
import hashlib
import io
import json
import pathlib
import sqlite3
import struct

import numpy
import tensorflow as tf


def read(root, name, kind="source"):
    root = pathlib.Path(root)
    if root.is_dir():
        return (root / name).read_bytes()
    with contextlib.closing(
        sqlite3.connect(root.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        if (
            db.execute(
                "SELECT value FROM metadata WHERE key='merge_complete'"
            ).fetchone()
            is None
        ):
            raise ValueError("Dataset archive is incomplete")
        row = db.execute(
            "SELECT sha256,data FROM blobs WHERE kind=? AND name=?",
            (kind, name),
        ).fetchone()
    if row is None:
        raise ValueError(f"Missing archive member {kind}/{name}")
    checksum, payload = row
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f"Corrupt archive member {kind}/{name}")
    return payload


def summary(root):
    return json.loads(read(root, "dataset_summary.json"))


def record_batches(root, name):
    """Amortize Python crossings over 1,024 checksum-verified records."""
    if isinstance(name, numpy.ndarray):
        name = name.item()
    if isinstance(name, bytes):
        name = name.decode()
    payload = read(root, pathlib.Path(name).name)
    rows = []
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
        while header := stream.read(12):
            if len(header) != 12:
                raise ValueError("Truncated TFRecord header")
            length = struct.unpack_from("<Q", header)[0]
            raw = stream.read(length)
            footer = stream.read(4)
            if len(raw) != length or len(footer) != 4:
                raise ValueError("Truncated TFRecord payload")
            rows.append(raw)
            if len(rows) == 1024:
                yield numpy.asarray(rows, dtype=object)
                rows.clear()
    if rows:
        yield numpy.asarray(rows, dtype=object)


def dataset(root, name):
    return tf.data.Dataset.from_generator(
        lambda value: record_batches(root, value),
        args=(name,),
        output_signature=tf.TensorSpec([None], tf.string),
    ).unbatch()
