"""Build verified, aligned action-boundary labels beside immutable records."""

import argparse
import collections
import concurrent.futures
import functools
import gzip
import hashlib
import json
import multiprocessing
import pathlib
import time
import zipfile

import numpy
import tensorflow as tf

from log_dataset import boundary_outcomes
from model import outcomes


def write_json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    with pathlib.Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@functools.lru_cache(maxsize=8)
def open_archive(path):
    return zipfile.ZipFile(path)


def game_labels(game, fallback):
    path = pathlib.Path(game["archive"])
    if not path.is_file():
        if not fallback:
            raise FileNotFoundError(path)
        path = pathlib.Path(fallback) / path.name
    raw = open_archive(str(path)).read(game["member"])
    original_hash = hashlib.sha256(raw).hexdigest()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    events = [json.loads(line) for line in raw.splitlines()]
    outcomes.normalize_recorded_endings(events)
    hands = []
    for event in events:
        if event["type"] == "start_kyoku":
            hands.append([])
        if hands and event["type"] != "end_game":
            hands[-1].append(event)
    labels = collections.defaultdict(list)
    for hand in hands:
        start = hand[0]
        hand_id = f"{start['bakaze']}{start['kyoku']}-{start['honba']}"
        discards = [0] * 4
        wall = 70
        kans = 0
        for index, event in enumerate(hand):
            kind = event["type"]
            if kind == "tsumo":
                wall -= 1
            if kind == "dahai":
                discards[event["actor"]] += 1
            if kind in {"ankan", "kakan", "daiminkan"}:
                kans += 1
            if kind == "tsumo":
                candidates = [(event["actor"], phase) for phase in (0, 2, 3, 4)]
            elif kind in {"chi", "pon"}:
                candidates = [(event["actor"], phase) for phase in (0, 2)]
            elif kind in {"dahai", "ankan", "kakan"}:
                candidates = [
                    (actor, phase)
                    for actor in range(4)
                    if actor != event["actor"]
                    for phase in ((1, 4) if kind == "dahai" else (4,))
                ]
            else:
                continue
            for actor, phase in candidates:
                counts = tuple(
                    discards[(actor + seat) % 4] for seat in range(4)
                )
                key = (hand_id, actor, phase, wall, kans, counts)
                labels[key].append((hand, index + 1))
    return labels, original_hash, str(path)


def build_shard(task):
    root, output, manifest, games, fallback = task
    output = pathlib.Path(output)
    root = pathlib.Path(root)
    receipt = output / manifest["path"].replace(".tfrecord.gz", ".json")
    if receipt.exists():
        result = json.loads(receipt.read_text())
        for row in result["files"]:
            if digest(output / row["path"]) != row["sha256"]:
                raise ValueError(f"Changed boundary labels: {row['path']}")
        return result
    started = time.monotonic()
    cache = {}
    counts = numpy.zeros(1 + len(boundary_outcomes.EVENTS), numpy.int64)
    phases = numpy.zeros((5, len(counts)), numpy.int64)
    files = []
    actual_archives = set()
    identities = {}
    for name, expected_count in (
        (manifest["path"], sum(manifest["counts"])),
        (manifest["validation_path"], manifest["validation_count"]),
    ):
        source = root / name
        expected_hash = manifest[
            "validation_sha256" if name.startswith("validation") else "sha256"
        ]
        source_hash = digest(source)
        if source_hash != expected_hash:
            raise ValueError(f"Source shard digest differs: {source}")
        values = bytearray()
        identity_hash = hashlib.sha256()
        for raw in tf.compat.v1.io.tf_record_iterator(
            str(source), options=tf.io.TFRecordOptions(compression_type="GZIP")
        ):
            example = tf.train.Example.FromString(raw).features.feature
            game_id = example["meta/game_id"].bytes_list.value[0].decode()
            if game_id not in cache:
                cache[game_id], archive_hash, archive_path = game_labels(
                    games[game_id], fallback
                )
                actual_archives.add(archive_path)
                recorded_hash = manifest.get(
                    "original_event_stream_sha256", {}
                ).get(game_id)
                if recorded_hash and archive_hash != recorded_hash:
                    raise ValueError(f"Archived replay changed: {game_id}")
                identities[game_id] = archive_hash
            phase = int.from_bytes(
                example["feature/decision_phase"].bytes_list.value[0],
                "little",
            )
            hand_id = example["meta/kyoku_id"].bytes_list.value[0].decode()
            actor = example["meta/actor"].int64_list.value[0]
            decision = example["meta/decision_index"].int64_list.value[0]
            packed = int.from_bytes(
                example["feature/opponent_discard_count"].bytes_list.value[0],
                "little",
            )
            discards = tuple((packed >> (6 * seat)) & 63 for seat in range(4))
            wall = int.from_bytes(
                example["feature/live_wall_count"].bytes_list.value[0], "little"
            )
            kans = int.from_bytes(
                example["feature/total_kan_count"].bytes_list.value[0], "little"
            )
            key = (hand_id, actor, phase, wall, kans, discards)
            candidates = cache[game_id].get(key, ())
            if len(candidates) != 1:
                raise ValueError(
                    f"Nonunique event alignment: {game_id}/{key}: "
                    f"{len(candidates)} matches"
                )
            hand, next_index = candidates[0]
            win = int.from_bytes(
                example["label/win_action"].bytes_list.value[0],
                "little",
                signed=True,
            )
            value = boundary_outcomes.resolve(
                hand,
                actor=actor,
                start_index=next_index,
                phase=phase,
                win_action=win if phase == 4 else None,
            )
            values.append(value)
            identity_hash.update(
                json.dumps(
                    (game_id, decision, *key, next_index), separators=(",", ":")
                ).encode()
                + b"\n"
            )
            if name == manifest["path"]:
                counts[value] += 1
                phases[phase, value] += 1
        if len(values) != expected_count:
            raise ValueError(f"Record count mismatch in {source}")
        path = output / name.replace(".tfrecord.gz", ".boundary.bin")
        temporary = path.with_name(path.name + ".partial")
        temporary.write_bytes(values)
        temporary.replace(path)
        files.append(
            {
                "path": path.name,
                "records": len(values),
                "sha256": digest(path),
                "source_sha256": source_hash,
                "identity_sha256": identity_hash.hexdigest(),
            }
        )
    result = {
        "files": files,
        "counts": counts.tolist(),
        "phase_counts": phases.tolist(),
        "archive_members": identities,
        "actual_archives": sorted(actual_archives),
        "seconds": time.monotonic() - started,
    }
    write_json(receipt, result)
    return result


def run(args):
    root = pathlib.Path(args.data).resolve()
    output = pathlib.Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "dataset_summary.json").read_text())
    games = {
        game["game_id"]: game
        for line in (root / "games.jsonl").read_text().splitlines()
        if (game := json.loads(line))
    }
    # Some merged corpora have partial shards at source boundaries. Use the
    # original manifest's member inventory where present; otherwise all game
    # identities are resolved by the TFRecord metadata itself.
    plan = {
        "version": 1,
        "data": str(root),
        "dataset_summary_sha256": digest(root / "dataset_summary.json"),
        "games_sha256": digest(root / "games.jsonl"),
        "events": [list(event) for event in boundary_outcomes.EVENTS],
        "survive_class": 0,
        "archive_fallback": args.archive_fallback,
        "source_sha256": {
            name: digest(pathlib.Path(__file__).with_name(name))
            for name in (
                "boundary_labels.py",
                "boundary_outcomes.py",
                "replay.py",
            )
        },
    }
    if (output / "plan.json").exists():
        if json.loads((output / "plan.json").read_text()) != plan:
            raise ValueError("Boundary inputs changed; choose a fresh output")
    else:
        write_json(output / "plan.json", plan)
    selected = summary["shard_manifest"]
    if args.limit_shards:
        selected = selected[: args.limit_shards]
    # Fork shares the read-only source inventory and loaded modules. Workers
    # only use protobuf and replay CPU operations, never TensorFlow execution.
    global GAME_INVENTORY
    GAME_INVENTORY = games
    started = time.monotonic()
    total = numpy.zeros(1 + len(boundary_outcomes.EVENTS), numpy.int64)
    total_phases = numpy.zeros((5, len(total)), numpy.int64)
    files = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("fork"),
    ) as pool:
        tasks = (
            (str(root), str(output), row, args.archive_fallback)
            for row in selected
        )
        for number, result in enumerate(pool.map(worker, tasks), 1):
            total += result["counts"]
            total_phases += result["phase_counts"]
            files.extend(result["files"])
            status = {
                "shards": number,
                "total_shards": len(selected),
                "records": int(total.sum()),
                "immediate": int(total[1:].sum()),
                "elapsed_seconds": time.monotonic() - started,
            }
            write_json(output / "status.json", status)
            if number % 32 == 0 or number == len(selected):
                print(json.dumps(status), flush=True)
    write_json(
        output / ("sample.json" if args.limit_shards else "complete.json"),
        {
            **plan,
            **status,
            "counts": total.tolist(),
            "phase_counts": total_phases.tolist(),
            "files": files,
        },
    )


def worker(task):
    root, output, row, fallback = task
    return build_shard((root, output, row, GAME_INVENTORY, fallback))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--archive-fallback")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit-shards", type=int)
    run(parser.parse_args())
