import hashlib
import json
import sqlite3

import pytest
import tensorflow as tf

from log_dataset import dataset_archive


def test_archive_matches_records_and_rejects_corruption(tmp_path):
    shard = tmp_path / "train-00000.tfrecord.gz"
    rows = [b"record-one", b"record-two" * 30, b"last"]
    with tf.io.TFRecordWriter(str(shard), options="GZIP") as writer:
        for row in rows:
            writer.write(row)
    archive = tmp_path / "dataset.sqlite"
    with sqlite3.connect(archive) as db:
        db.execute("CREATE TABLE metadata (key TEXT,value TEXT)")
        db.execute(
            "CREATE TABLE blobs (kind TEXT,name TEXT,sha256 TEXT,data BLOB)"
        )
        for name, raw in [
            (shard.name, shard.read_bytes()),
            ("dataset_summary.json", b'{"examples":3}'),
        ]:
            db.execute(
                "INSERT INTO blobs VALUES (?,?,?,?)",
                ("source", name, hashlib.sha256(raw).hexdigest(), raw),
            )
        db.commit()
        with pytest.raises(ValueError, match="incomplete"):
            dataset_archive.read(archive, shard.name)
        db.execute(
            "INSERT INTO metadata VALUES (?,?)",
            ("merge_complete", json.dumps({"files": 2})),
        )
        db.commit()
        assert dataset_archive.summary(archive) == {"examples": 3}
        assert (
            next(dataset_archive.record_batches(archive, shard.name)).tolist()
            == rows
        )
        with pytest.raises(ValueError, match="Missing"):
            dataset_archive.read(archive, "absent")
        db.execute(
            "UPDATE blobs SET data=? WHERE name=?", (b"broken", shard.name)
        )
        db.commit()
        with pytest.raises(ValueError, match="Corrupt"):
            next(dataset_archive.record_batches(archive, shard.name))
