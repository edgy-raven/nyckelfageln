"""Recover matched actions, settlements and beliefs from duplicate South."""

import argparse
import concurrent.futures
import gzip
import hashlib
import itertools
import json
import pathlib
import types

import numpy as np

from log_dataset import (
    _native_collection,
    records,
    training_targets,
)
from model import outcomes
from training import evaluate, match_trace, self_play


def divergence(left, right):
    """Index of the first unequal event, including private draws."""
    return next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b), None
    )


def discover(events, seed):
    collector = _native_collection.NativeCollector.from_match(
        json.dumps(events), seed
    )
    rows = []
    while (request := collector.next()) is not None:
        for i, actor in enumerate(request["seat"]):
            decision = match_trace.decision(request, i, events)
            if decision:
                rows.append(
                    (request["event"][i], request["hand"][i], actor, decision)
                )
        collector.submit_recorded()
    collector.finish()
    return rows


def branch_indices(logs, streams):
    """Match one different choice before any difference in observed events."""
    fork = divergence(*logs)
    if fork is None:
        return None, None
    right = {
        (i, a, d[0]): (n, d)
        for n, (i, _, a, d) in enumerate(streams[1])
        if i <= fork
    }
    for n, (i, _, a, d) in enumerate(streams[0]):
        if i > fork:
            break
        other = right.get((i, a, d[0]))
        if other is not None:
            j, b = other
            if d[1] != b[1] and d[2:] == b[2:]:
                return n, j
    return None, None


def targets(head, action):
    if head == 0:
        return dict(discard_action=action)
    if head == 1:
        return dict(
            riichi_action=action // 37, continuation_discard=action % 37
        )
    if head == 2:
        if action in (0, 149):
            return dict(response_action=3 if action else 0)
        option, cut = divmod(action - 1, 37)
        return dict(
            response_action=2 if option == 3 else 1,
            chi_pattern=option if option < 3 else -1,
            continuation_discard=cut,
        )
    if head == 3:
        return dict(kan_action=action)
    assert head == 4
    return dict(win_action=action)


def matched_branches(logs, streams):
    """Check all six rotation pairs without reusing decisions."""
    matched = {}
    for a, b in itertools.combinations(range(len(logs)), 2):
        i, j = branch_indices((logs[a], logs[b]), (streams[a], streams[b]))
        if i is None or (a, i) in matched or (b, j) in matched:
            continue
        matched[a, i] = len(matched)
        matched[b, j] = len(matched)
    return matched


def recorded_policy(samples, event, actor, decision):
    if samples is None:
        return None
    head, choice, legal = decision[:3]
    key = (event, actor, head)
    if key not in samples:
        raise ValueError(f"Missing behavior at {key}")
    picked, encoded = samples.pop(key)
    raw = bytes.fromhex(encoded)
    n = len(raw) // 5
    ids = np.frombuffer(raw, np.uint8, count=n)
    p = np.frombuffer(raw, "<f4", offset=n)
    if (
        choice != picked
        or not np.array_equal(
            ids, np.flatnonzero(np.frombuffer(legal, np.bool_))
        )
        or not np.isfinite(p).all()
        or p.min() < 0
        or abs(float(p.sum()) - 1) > 1e-5
        or not p[ids == choice].item() > 0
    ):
        raise ValueError(f"Wrong action or behavior probabilities at {key}")
    return raw


def collect(task):
    directory, games = task
    seed = games[0]["seed"]
    logs = [evaluate.match_replay(directory / g["replay"]) for g in games]
    policies = []
    for game, log in zip(games, logs, strict=True):
        samples = log[-1].pop("policy_samples", None)
        if game.get("sampled", False) != (samples is not None):
            raise ValueError("Missing or unexpected sampling record")
        if samples is None:
            policies.append(None)
        else:
            by_key = {(i, a, h): (choice, p) for i, a, h, choice, p in samples}
            if len(by_key) != len(samples):
                raise ValueError("Duplicate behavior record")
            policies.append(by_key)
    streams = [discover(log, seed) for log in logs]
    matched = matched_branches(logs, streams)
    pairs = [None] * len(matched)
    singles = []
    for rotation, (game, log, rows) in enumerate(
        zip(games, logs, streams, strict=True)
    ):
        seat = game["new_seats"][0]
        outcomes.normalize_draw_payments(log)
        decisions = [row[3] for row in rows]
        packed = match_trace.boards(decisions)
        indices = np.array(
            [[0, hand, actor, index] for index, hand, actor, _ in rows]
        )
        # Played routes use the first tenpai witness. Leave the historical
        # search label unknown without running a search for every choice.
        beliefs = training_targets.label_rollouts(
            [log], indices, packed, root_affinity=-1
        )
        boundaries = self_play.boundary_events(
            [log],
            indices,
            packed,
            np.array([d[1] for d in decisions], dtype=np.int32),
        )
        starts = [
            i for i, e in enumerate(log) if e["type"] == "start_kyoku"
        ] + [len(log)]
        hands = [log[a:b] for a, b in zip(starts, starts[1:])]
        endings = [outcomes.terminal_ending(h) for h in hands]
        payments = [outcomes.terminal_payments(h) for h in hands]
        for n, (event, hand, actor, d) in enumerate(rows):
            ending = endings[hand].copy()
            source = ending["round_end_source"]
            if source >= 0:
                ending["round_end_source"] = (int(source) - actor) % 4
            ending["round_end_tenpai"] = np.roll(
                ending["round_end_tenpai"], -actor
            )
            paid = np.roll(packed["riichi_state"][n] == 2, actor)
            labels = dict(
                game_id=f"duplicate-{seed}-{seat}",
                kyoku_id=str(starts[hand]),
                actor=actor,
                decision_index=n,
                terminal_payment=outcomes.relative_payments(
                    payments[hand], actor, paid
                ),
                boundary_event=boundaries[n],
                **targets(d[0], d[1]),
                **ending,
                **{name: v[n] for name, v in beliefs.items()},
            )
            slot = matched.get((rotation, n))
            policy = recorded_policy(policies[rotation], event, actor, d)
            item = (d, labels, slot is not None, seed, seat, hand, policy)
            if slot is None:
                singles.append(item)
            else:
                pairs[slot] = item
    return pairs + singles


def encode(rows):
    batch = match_trace.boards([x[0] for x in rows])
    empty = {
        name: np.zeros(spec["shape"], spec["dtype"])
        for name, spec in records.LABELS.items()
    }
    for name in (
        "discard_action",
        "win_action",
        "response_action",
        "riichi_action",
        "kan_action",
        "chi_pattern",
        "continuation_discard",
    ):
        empty[name] = -1
    owners = batch["post_call_owner"]
    for index, (_, labels, paired, seed, seat, hand, policy) in enumerate(rows):
        begin, end = np.searchsorted(owners, [index, index + 1])
        features = {
            k: v[begin:end] if k.startswith("post_call_") else v[index]
            for k, v in batch.items()
        }
        features["post_call_owner"] = owners[begin:end] - index
        item = types.SimpleNamespace(
            features=features,
            reference_inputs={
                name: np.zeros(5, np.int8) for name in records.REFERENCE_INPUTS
            },
            **{**empty, **labels},
        )
        yield paired, match_trace.pack(
            records.serialize_observation(item),
            actor=item.actor,
            seed=seed,
            seat=seat,
            hand=hand,
            order=item.decision_index,
            policy=policy,
        )


def archive_group(task):
    """Compress one wall group inside its worker, before transfer."""
    rows = collect(task)
    data = bytearray()
    pairs = 0
    for paired, raw in encode(rows):
        pairs += int(paired)
        data.extend(bytes([paired]) + len(raw).to_bytes(4, "little") + raw)
    assert pairs % 2 == 0
    return (
        gzip.compress(data, compresslevel=5, mtime=0),
        pairs,
        len(rows) - pairs,
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(directory, output, workers, limit=None):
    manifest = evaluate.match_manifest(directory)
    games = evaluate.indexed_games(directory, manifest)
    if len(games) != 10000 and "stopping" not in manifest:
        raise ValueError("Expected 2500 duplicate groups")
    tasks = [(directory, games[i : i + 4]) for i in range(0, len(games), 4)]
    pairs = singles = 0
    tasks = tasks[:limit]
    path = output.with_suffix(".pending")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers
    ) as pool, path.open("wb") as stream:
        parts = (
            item
            for batch in itertools.batched(tasks, workers * 4)
            for item in pool.map(archive_group, batch)
        )
        for i, (data, p, s) in enumerate(parts):
            stream.write(data)
            pairs += p
            singles += s
            if i % 200 == 0:
                print(i, pairs, singles, flush=True)
    assert pairs % 2 == 0 and singles
    path.replace(output)
    result = dict(
        format=(
            match_trace.MAGIC
            if manifest.get("temperature")
            else match_trace.GREEDY
        ).decode(),
        ron_payments=True,
        training_seed=manifest["seed"],
        holdout_seed=None,
        games=4 * len(tasks),
        pairs=pairs // 2,
        singles=singles,
        sha256=digest(output),
    )
    output.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    build(**vars(parser.parse_args()))
