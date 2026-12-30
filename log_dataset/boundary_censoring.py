"""Audit and exclude legacy call-pass labels censored by proven triple ron."""

import argparse
import concurrent.futures
import json
import multiprocessing
import pathlib
import time

import numpy
import tensorflow as tf

from log_dataset import boundary_labels, boundary_outcomes, replay

ABORT = boundary_outcomes.EVENT_INDEX[3, -1, 0, 16]


def audit_file(task):
    data, boundary, row, fallback = task
    source = pathlib.Path(data) / row["path"].replace(
        ".boundary.bin", ".tfrecord.gz"
    )
    labels = numpy.fromfile(pathlib.Path(boundary) / row["path"], numpy.uint8)
    offsets = set(numpy.flatnonzero(labels == ABORT).tolist())
    if not offsets:
        return None
    if boundary_labels.digest(source) != row["source_sha256"]:
        raise ValueError(f"Source changed: {source}")
    cache = {}
    cases = []
    for offset, raw in enumerate(
        tf.compat.v1.io.tf_record_iterator(
            str(source), options=tf.io.TFRecordOptions(compression_type="GZIP")
        )
    ):
        if offset not in offsets:
            continue
        fields = tf.train.Example.FromString(raw).features.feature
        phase = int.from_bytes(
            fields["feature/decision_phase"].bytes_list.value[0], "little"
        )
        if phase != 1:
            continue
        game = fields["meta/game_id"].bytes_list.value[0].decode()
        hand = fields["meta/kyoku_id"].bytes_list.value[0].decode()
        actor = fields["meta/actor"].int64_list.value[0]
        decision = fields["meta/decision_index"].int64_list.value[0]
        response = int.from_bytes(
            fields["label/response_action"].bytes_list.value[0],
            "little",
            signed=True,
        )
        if game not in cache:
            cache[game] = boundary_labels.game_labels(GAMES[game], fallback)
        candidates, source_hash, archive = cache[game]
        packed = int.from_bytes(
            fields["feature/opponent_discard_count"].bytes_list.value[0],
            "little",
        )
        discards = tuple((packed >> (6 * seat)) & 63 for seat in range(4))
        wall = int.from_bytes(
            fields["feature/live_wall_count"].bytes_list.value[0], "little"
        )
        kans = int.from_bytes(
            fields["feature/total_kan_count"].bytes_list.value[0], "little"
        )
        matches = candidates[hand, actor, phase, wall, kans, discards]
        if len(matches) != 1:
            raise ValueError(f"Nonunique legacy boundary: {game}/{hand}")
        events, next_index = matches[0]
        state = replay.Replay(game, events)
        for index, _ in state.replay_events():
            if index == next_index - 1:
                claims = replay.triple_ron_claims(state, index, next_index)
                break
        excluded = response == 0 and actor in claims
        cases.append(
            {
                "offset": offset,
                "game_id": game,
                "kyoku_id": hand,
                "actor": actor,
                "decision_index": decision,
                "response_action": response,
                "event_offset": next_index,
                "partition": fields["critic/partition"].int64_list.value[0],
                "excluded": excluded,
                "reason": (
                    "response_intention_censored_by_proven_triple_ron"
                    if excluded
                    else "retained_without_proof_of_censoring"
                ),
                "claimants": list(claims),
                "archive": archive,
                "member": GAMES[game]["member"],
                "archive_member_sha256": source_hash,
            }
        )
    if not cases:
        return None
    return {
        "path": source.name,
        "source_sha256": row["source_sha256"],
        "source_records": row["records"],
        "excluded_offsets": [
            case["offset"] for case in cases if case["excluded"]
        ],
        "cases": cases,
    }


def run(args):
    data = pathlib.Path(args.data)
    boundary = pathlib.Path(args.boundary)
    output = pathlib.Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").exists():
        raise FileExistsError(
            "Censoring receipt is immutable; use a new output"
        )
    manifest = json.loads((boundary / "complete.json").read_text())
    global GAMES
    GAMES = {
        game["game_id"]: game
        for line in (data / "games.jsonl").read_text().splitlines()
        if (game := json.loads(line))
    }
    started = time.monotonic()
    files = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("fork"),
    ) as pool:
        tasks = (
            (str(data), str(boundary), row, args.archive_fallback)
            for row in manifest["files"]
        )
        for result in pool.map(audit_file, tasks):
            if result is not None:
                files.append(result)
    counts = numpy.zeros(10, numpy.int64)
    validation = 0
    for row in files:
        for case in row["cases"]:
            if case["excluded"]:
                if row["path"].startswith("validation"):
                    validation += 1
                else:
                    counts[case["partition"]] += 1
    receipt = {
        "version": 1,
        "dataset_summary_sha256": boundary_labels.digest(
            data / "dataset_summary.json"
        ),
        "boundary_complete_sha256": boundary_labels.digest(
            boundary / "complete.json"
        ),
        "source_sha256": {
            str(path): boundary_labels.digest(path)
            for path in (pathlib.Path(__file__), pathlib.Path(replay.__file__))
        },
        "policy": (
            "Exclude only inferred RESPONSE-pass rows preceding proven "
            "triple ron; preserve observed originating actions and "
            "unresolved cases"
        ),
        "files": files,
        "excluded_partition_counts": counts.tolist(),
        "excluded_validation_rows": validation,
        "excluded_training_rows": int(counts[:7].sum()),
        "audited_response_abort_rows": sum(len(row["cases"]) for row in files),
        "elapsed_seconds": time.monotonic() - started,
    }
    boundary_labels.write_json(output / "complete.json", receipt)
    print(
        json.dumps(
            {
                key: value
                for key, value in receipt.items()
                if key not in {"files", "source_sha256"}
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--archive-fallback")
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args())
