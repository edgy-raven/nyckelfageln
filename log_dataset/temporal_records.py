"""Rebuild verified recorded decisions with viewer-specific event prefixes."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import multiprocessing
import pathlib
import shutil
import time

import numpy
import tensorflow as tf

from log_dataset import (
    _native_collection,
    boundary_labels,
    call_states,
    records,
    training_data,
)

REMOVED = {
    "call_efficiency",
    "call_discard_ukeire_count",
    "discard_retained_genbutsu",
}
digest = boundary_labels.digest


def visible_end(hand, end):
    # The label identity ends at the trigger. Recorded replay also applies
    # consecutive public dora reveals before offering the draw decision.
    if hand[end - 1]["type"] == "tsumo":
        while end < len(hand) and hand[end]["type"] == "dora":
            end += 1
    return end


def prefix(fields, cache, manifest, identity):
    def raw(name):
        return fields[name].bytes_list.value[0]

    def number(name):
        return int.from_bytes(raw("feature/" + name), "little")

    game = raw("meta/game_id").decode()
    actor = fields["meta/actor"].int64_list.value[0]
    decision = fields["meta/decision_index"].int64_list.value[0]
    if game not in cache:
        labels, sha, _ = boundary_labels.game_labels(
            GAMES[game], ARCHIVE_FALLBACK
        )
        if (
            manifest.get("original_event_stream_sha256", {}).get(game, sha)
            != sha
        ):
            raise ValueError(f"Changed game {game}")
        cache[game] = labels, {}
    labels, frames = cache[game]
    packed = number("opponent_discard_count")
    key = (
        raw("meta/kyoku_id").decode(),
        actor,
        number("decision_phase"),
        number("live_wall_count"),
        number("total_kan_count"),
        tuple((packed >> i) & 63 for i in (0, 6, 12, 18)),
    )
    ((hand, end),) = labels[key]
    identity.update(
        json.dumps((game, decision, *key, end), separators=(",", ":")).encode()
        + b"\n"
    )
    end = visible_end(hand, end)
    if end > 192:
        raise ValueError(f"History overflow {game} {key}")
    if key[0] not in frames:
        frames[key[0]] = _native_collection.hand_frames(
            json.dumps(hand).encode()
        )
    start = actor * (len(hand) * 8 + 37)
    initial = frames[key[0]][start : start + 37]
    if sum(initial) != 13:
        raise ValueError(f"Incomplete initial hand {game} {key}")
    fields["feature/initial_hand"].bytes_list.value[:] = [initial]
    start += 37
    history = frames[key[0]][start : start + end * 8]
    if 1 + history[::8].count(10) != sum(raw("reference/dora_valid")):
        raise ValueError(f"Dora visibility mismatch {game} {key}")
    return history


def sidecar(folder, row, sha):
    path = ROOT / folder / row["path"]
    if sha != row["source_sha256"] or digest(path) != row["sha256"]:
        raise ValueError(f"Sidecar mismatch {path}")
    return path.read_bytes()


def convert(row, key, cache):
    name = row[key + "path"]
    source = ROOT / "data" / name
    target = OUTPUT / name
    tmp = target.with_suffix(".tmp")
    sha = row[key + "sha256"]
    if digest(source) != sha:
        raise ValueError(f"Input mismatch {source}")
    labels = BOUNDARY[name.replace(".tfrecord.gz", ".boundary.bin")]
    boundary = sidecar("boundary-labels", labels, sha)
    threats = sidecar("threat-flags", THREATS[name], sha)
    censored = EXCLUDED.get(name, ())
    identity = hashlib.sha256()
    count = 0
    options = tf.io.TFRecordOptions(compression_type="GZIP")
    with tf.io.TFRecordWriter(str(tmp), options) as writer:
        for index, raw in enumerate(
            tf.compat.v1.io.tf_record_iterator(str(source), options)
        ):
            example = tf.train.Example.FromString(raw)
            fields = example.features.feature
            history = prefix(fields, cache, row, identity)
            fields["feature/public_events"].bytes_list.value[:] = [history]
            fields[records.BOUNDARY_FIELD].int64_list.value[:] = [
                boundary[index]
            ]
            fields[records.THREAT_FIELD].int64_list.value[:] = [threats[index]]
            if index in censored:
                fields["meta/censored"].int64_list.value[:] = [1]
            for field in REMOVED:
                del fields["feature/" + field]
            call = fields["feature/post_call"].bytes_list.value
            if call[0]:
                old = numpy.frombuffer(call[0], OLD_CALL)
                new = numpy.zeros(len(old), call_states.STORED_CALL_DTYPE)
                new["option"] = old["option"]
                new["features"]["initial_hand"] = numpy.frombuffer(
                    fields["feature/initial_hand"].bytes_list.value[0],
                    numpy.int8,
                )
                for field in COPY_FIELDS:
                    new["features"][field] = old["features"][field]
                new["features"]["public_events"].reshape(len(old), -1)[
                    :, : len(history)
                ] = numpy.frombuffer(history, numpy.int8)
                call[0] = new.tobytes()
            writer.write(example.SerializeToString())
            count += 1
    if (
        count != len(boundary)
        or count != len(threats)
        or identity.hexdigest() != labels["identity_sha256"]
    ):
        raise ValueError(
            f"Identity mismatch {name} {count} {identity.hexdigest()} {labels}"
        )
    tmp.replace(target)
    row[key + "sha256"] = digest(target)
    row[key + "bytes"] = target.stat().st_size
    return count


def shard(row):
    receipt = OUTPUT / row["path"].replace(".tfrecord.gz", ".tfrecord.json")
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if all(
            digest(OUTPUT / previous[p + "path"]) == previous[p + "sha256"]
            for p in ("", "validation_")
        ):
            return previous
    cache = {}
    row = dict(row)
    train = convert(row, "", cache)
    val = convert(row, "validation_", cache)
    if train != sum(row["counts"]) or val != row["validation_count"]:
        raise ValueError(row["path"])
    training_data.write_json(receipt, row)
    return row


def main():
    global ROOT, OUTPUT, BOUNDARY, EXCLUDED, THREATS, GAMES
    global OLD_CALL, COPY_FIELDS, ARCHIVE_FALLBACK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--archive-fallback", type=pathlib.Path)
    args = parser.parse_args()
    ARCHIVE_FALLBACK = args.archive_fallback
    ROOT = args.root.resolve()
    OUTPUT = args.output.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / ".build.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = ROOT / "data"
    if OUTPUT == source:
        raise ValueError("Build in a new directory")
    summary_path = source / "dataset_summary.json"
    summary = json.loads(summary_path.read_text())
    plan = {
        "original": digest(summary_path),
        "sample": args.sample,
        "producer": digest(pathlib.Path(__file__)),
        "native": digest(pathlib.Path(_native_collection.__file__)),
    }

    if ARCHIVE_FALLBACK:
        plan["archive_fallback"] = str(ARCHIVE_FALLBACK.resolve())

    def inventory(name):
        path = ROOT / name / "complete.json"
        data = json.loads(path.read_text())
        if data["dataset_summary_sha256"] != plan["original"]:
            raise ValueError(name)
        plan[name] = digest(path)
        return data

    boundary = inventory("boundary-labels")
    censor = inventory("boundary-censoring")
    if censor["boundary_complete_sha256"] != plan["boundary-labels"]:
        raise ValueError("Censoring mismatch")
    BOUNDARY = {item["path"]: item for item in boundary["files"]}
    EXCLUDED = {
        item["path"]: item["excluded_offsets"] for item in censor["files"]
    }
    THREATS = {
        item["source"]: item for item in inventory("threat-flags")["files"]
    }
    plan["games"] = digest(source / "games.jsonl")
    if plan["games"] != boundary["games_sha256"]:
        raise ValueError("Game inventory mismatch")
    path = OUTPUT / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Changed inputs")
    training_data.write_json(path, plan)
    with (source / "games.jsonl").open() as stream:
        GAMES = {r["game_id"]: r for r in map(json.loads, stream)}
    old = summary["input_schema"]
    OLD_CALL = numpy.dtype(
        [
            ("option", "int8"),
            (
                "features",
                [
                    (k, v["dtype"], tuple(v["shape"]))
                    for k, v in old.items()
                    if k != "rb1_riichi"
                ],
            ),
        ]
    )
    COPY_FIELDS = [k for k in old if k not in REMOVED and k != "rb1_riichi"]
    schema = {k: v for k, v in old.items() if k not in REMOVED}
    schema["initial_hand"] = _native_collection.INPUTS["initial_hand"]
    schema["public_events"] = _native_collection.INPUTS["public_events"]
    if not records.compatible_input_schema(schema):
        raise ValueError("Unexpected schema")
    rows = summary["shard_manifest"]
    if args.sample:
        rows = [rows[i] for i in (0, 451, len(rows) - 1)]
    started = time.monotonic()
    output = []
    total = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        for index, row in enumerate(pool.map(shard, rows), 1):
            output.append(row)
            total += sum(row["counts"]) + row["validation_count"]
            if index % 25 == 0 or index == len(rows):
                status = dict(
                    shards=index,
                    total_shards=len(rows),
                    rows=total,
                    seconds=time.monotonic() - started,
                )
                training_data.write_json(OUTPUT / "status.json", status)
                print(status, flush=True)
    if (
        not args.sample
        and total != summary["examples"] + summary["validation_examples"]
    ):
        raise ValueError("Record count changed")
    summary.update(input_schema=schema, shard_manifest=output, temporal=plan)
    if args.sample:
        summary["partition_counts"] = numpy.sum(
            [r["counts"] for r in output], axis=0
        ).tolist()
        summary["examples"] = sum(summary["partition_counts"])
        summary["validation_examples"] = sum(
            r["validation_count"] for r in output
        )
    shutil.copyfile(source / "games.jsonl", OUTPUT / "games.jsonl")
    training_data.write_json(OUTPUT / "dataset_summary.json", summary)


if __name__ == "__main__":
    main()
