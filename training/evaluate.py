"""Native matches and paired estimates over full seat rotations."""

import argparse
import atexit
import concurrent.futures
import gzip
import hashlib
import itertools
import json
import multiprocessing
import pathlib
import secrets
import shutil
import time

import numpy

from model import outcomes
from training import reporting, sampling

WORKER_POLICIES = {}
MATCH_FORMAT = "riichienv_duplicate_south"
BEHAVIOR_COUNTS = (
    "hands",
    "riichi_hands",
    "wins",
    "dealin_hands",
    "riichi_wins",
    "riichi_dealins",
)
BEHAVIOR_RATES = (
    "riichi_rate",
    "win_rate",
    "dealin_rate",
    "riichi_win_rate",
    "riichi_dealin_rate",
)


def hand_behavior(events):
    """Count seat-hand outcomes, deduplicating multiple ron deal-ins."""
    counts = numpy.zeros((4, len(BEHAVIOR_COUNTS)), dtype=numpy.int64)
    for event in events:
        if event["type"] == "start_kyoku":
            reached, winners, dealins = set(), set(), set()
        elif event["type"] == "reach_accepted":
            reached.add(event["actor"])
        elif event["type"] == "hora":
            winners.add(event["actor"])
            if event["target"] != event["actor"]:
                dealins.add(event["target"])
        elif event["type"] == "end_kyoku":
            counts += numpy.array(
                [
                    [
                        1,
                        seat in reached,
                        seat in winners,
                        seat in dealins,
                        seat in reached and seat in winners,
                        seat in reached and seat in dealins,
                    ]
                    for seat in range(4)
                ]
            )
    return [dict(zip(BEHAVIOR_COUNTS, row.tolist())) for row in counts]


def behavior_rates(counts):
    """Pooled seat-hand rates; missing conditional denominators stay NaN."""
    denominator = counts[..., [0, 0, 0, 1, 1]]
    return numpy.divide(
        counts[..., 1:],
        denominator,
        out=numpy.full(denominator.shape, numpy.nan),
        where=denominator != 0,
    )


def scheduled_games(seed, games, training_seed=None):
    # Retained split archives have two seed ranges.
    if training_seed is not None:
        if games != 10000 or training_seed < seed + 500:
            raise ValueError(
                "Duplicate training seeds overlap or budget changed"
            )
        return scheduled_games(seed, 2000) | scheduled_games(
            training_seed, 8000
        )
    if games <= 0 or games % 4:
        raise ValueError("Evaluation requires complete four-game seat groups")
    return {
        (seed + wall, seat) for wall in range(games // 4) for seat in range(4)
    }


def match_key(row):
    if row["format"] != MATCH_FORMAT:
        raise ValueError("Evaluation requires duplicate South games")
    if row["new_seats"] not in ([0], [1], [2], [3]):
        raise ValueError("Expected one candidate seat per game")
    return row["seed"], row["new_seats"][0]


def match_manifest(directory):
    manifest = json.loads((directory / "evaluation.json").read_text())
    if manifest["format"] != MATCH_FORMAT:
        raise ValueError("Evaluation requires a duplicate South manifest")
    return manifest


def replay_header(event):
    if event["type"] != "start_game" or event.get("duplicate") is not True:
        raise ValueError(
            "Expected a replay generated under duplicate South rules"
        )


def match_replay(path):
    with gzip.open(path, "rt") as stream:
        events = [json.loads(line) for line in stream]
    if events:
        replay_header(events[0])
    return events


def indexed_games(directory, manifest):
    """Read the complete evaluated seed/seat grid used for training."""
    count = manifest["games"]
    if "stopping" in manifest:
        summary = json.loads((directory / "summary.json").read_text())
        if summary.get("stopped_early"):
            count = summary["compared_games"]
            rule = manifest["stopping"]
            if (
                count not in rule["looks"][:-1]
                or summary["seed_groups"] * 4 != count
                or not excludes(
                    summary["paired_bounds"]["rank_points"], rule["threshold"]
                )
            ):
                raise ValueError("Invalid early stop")
    requested = scheduled_games(
        manifest["seed"], count, manifest.get("training_seed")
    )
    with (directory / "games.jsonl").open() as stream:
        games = [json.loads(line) for line in stream]
    if (
        len(games) != len(requested)
        or {match_key(r) for r in games} != requested
    ):
        raise ValueError(
            "Match requires every scheduled seed and seat exactly once"
        )
    for game in games:
        seed, seat = match_key(game)
        if game.get("sampled", False) != bool(manifest.get("temperature")):
            raise ValueError("Game does not match evaluation sampling mode")
        if game["replay"] != f"replays/{seed}-{seat}.jsonl.gz":
            raise ValueError("Evaluation replay does not match its game")
        with gzip.open(directory / game["replay"], "rt") as stream:
            replay_header(json.loads(stream.readline()))
    return sorted(games, key=lambda game: game["replay"])


def completed_games(root, requested):
    root = pathlib.Path(root)
    path = root / "games.jsonl"
    if not path.exists():
        return []
    raw = path.read_bytes()
    complete = raw[: raw.rfind(b"\n") + 1]
    if complete != raw:
        path.write_bytes(complete)
    results = []
    for line in complete.splitlines():
        row = json.loads(line)
        seed, seat = match_key(row)
        if (seed, seat) not in requested or row[
            "replay"
        ] != f"replays/{seed}-{seat}.jsonl.gz":
            raise ValueError(
                "Unexpected evaluation replay for the requested seed and seat"
            )
        events = match_replay(root / row["replay"])
        if events and events[-1]["type"] == "end_game":
            row["behavior"] = hand_behavior(events)
            results.append(row)
    return results


def excludes(bounds, threshold):
    lo, hi = bounds
    return round(hi, 9) < threshold or round(lo, 9) > threshold


def summarize(results, bootstrap_seed=0, *, stopping=None):
    rotations = {}
    for row in results:
        seed, seat = match_key(row)
        rotation = rotations.setdefault(seed, {})
        if seat in rotation:
            raise ValueError("Expected one distinct candidate seat per game")
        rotation[seat] = row
    complete = [
        row
        for _, rotation in sorted(rotations.items())
        if len(rotation) == 4
        for _, row in sorted(rotation.items())
    ]
    if not complete:
        return None
    grouped = {}
    for row in complete:
        pair = grouped.setdefault(row["seed"], {"new": [], "old": []})
        rank_points = outcomes.saint3_jade_south(row["scores"], row["ranks"])
        for seat in range(4):
            pair["new" if seat in row["new_seats"] else "old"].append(
                [
                    row["ranks"][seat],
                    row["ranks"][seat] == 1,
                    row["ranks"][seat] == 4,
                    rank_points[seat],
                    row["scores"][seat],
                    outcomes.SAINT3_JADE_SOUTH_OFFSETS[row["ranks"][seat] - 1],
                ]
            )
    metrics = (
        "placement",
        "first",
        "fourth",
        "rank_points",
        "score",
        "placement_points",
    )
    clusters = {
        model: numpy.array(
            [numpy.mean(pair[model], 0) for pair in grouped.values()]
        )
        for model in ("new", "old")
    }
    difference = clusters["new"] - clusters["old"]
    generator = numpy.random.default_rng(bootstrap_seed)
    bootstrap = numpy.concatenate(
        [
            difference[
                generator.integers(
                    0, len(grouped), (min(64, 2000 - begin), len(grouped))
                )
            ].mean(1)
            for begin in range(0, 2000, 64)
        ]
    )
    summary = {
        "format": MATCH_FORMAT,
        "rank_point_formula": "ceil((final_score-25000)/1000 + ST3_offset)",
        "rank_point_offsets": list(outcomes.SAINT3_JADE_SOUTH_OFFSETS),
        "observed_games": len(results),
        "compared_games": len(complete),
        "seed_groups": len(grouped),
        "models": {
            model: dict(zip(metrics, values.mean(0).tolist()))
            for model, values in clusters.items()
        },
        "new_minus_old": dict(zip(metrics, difference.mean(0).tolist())),
        "paired_bounds": dict(
            zip(
                metrics,
                numpy.quantile(bootstrap, [0.025, 0.975], axis=0).T.tolist(),
            )
        ),
    }
    counts = {
        model: numpy.array(
            [
                [
                    sum(
                        row["behavior"][seat][name]
                        for row in rotation.values()
                        for seat in range(4)
                        if (seat in row["new_seats"]) == (model == "new")
                    )
                    for name in BEHAVIOR_COUNTS
                ]
                for _, rotation in sorted(rotations.items())
                if len(rotation) == 4
            ]
        )
        for model in ("new", "old")
    }
    rates = {
        model: behavior_rates(values.sum(0)) for model, values in counts.items()
    }
    draws = []
    for begin in range(0, 2000, 64):
        selected = generator.integers(
            0, len(grouped), (min(64, 2000 - begin), len(grouped))
        )
        draws.append(
            behavior_rates(counts["new"][selected].sum(1))
            - behavior_rates(counts["old"][selected].sum(1))
        )
    draws = numpy.concatenate(draws)
    if stopping and len(complete) in stopping["looks"]:
        # Bonferroni allocation across planned looks. Resample complete
        # walls, preserving all four rotations and the two sides together.
        tail = 0.025 / len(stopping["looks"])
        st3 = difference[:, metrics.index("rank_points")]
        rng = numpy.random.default_rng(bootstrap_seed)
        st3_draws = numpy.concatenate(
            [rng.choice(st3, (100, len(st3))).mean(axis=1) for _ in range(100)]
        )
        bounds = numpy.quantile(st3_draws, [tail, 1 - tail]).tolist()
        summary["paired_bounds"]["rank_points"] = bounds
        summary["stopping"] = stopping
        summary["stopped_early"] = len(complete) < stopping["looks"][
            -1
        ] and excludes(bounds, stopping["threshold"])
    summary["behavior_counts"] = {
        model: dict(zip(BEHAVIOR_COUNTS, values.sum(0).tolist()))
        for model, values in counts.items()
    }
    for model, values in rates.items():
        summary["models"][model].update(
            {
                name: float(value) if numpy.isfinite(value) else None
                for name, value in zip(BEHAVIOR_RATES, values)
            }
        )
    for index, name in enumerate(BEHAVIOR_RATES):
        difference = rates["new"][index] - rates["old"][index]
        summary["new_minus_old"][name] = (
            float(difference) if numpy.isfinite(difference) else None
        )
        finite = draws[:, index][numpy.isfinite(draws[:, index])]
        summary["paired_bounds"][name] = (
            numpy.quantile(finite, [0.025, 0.975]).tolist()
            if len(finite)
            else None
        )
    return summary


def start_worker(root, devices, stochastic, q_greedy=False):
    from training import frozen_policy

    device = devices.get()
    for name in ("new", "old"):
        WORKER_POLICIES[name] = frozen_policy.FrozenPolicy(
            model_path=root / name / "saved_model",
            device=device,
            memory_mb=1536,
            stochastic=stochastic,
            q_greedy=q_greedy and name == "new",
        )
        atexit.register(WORKER_POLICIES[name].close)


def play_games(tasks):
    import riichienv

    for policy in WORKER_POLICIES.values():
        policy.reset([seed for _, seed, _ in tasks])
    rule = riichienv.GameRule.default_tenhou()
    rule.duplicate = True
    games = [
        riichienv.RiichiEnv(game_mode=2, seed=seed, rule=rule)
        for _, seed, _ in tasks
    ]
    observations = [env.reset(oya=0) for env in games]
    while any(not env.done() for env in games):
        choices = [{} for _ in games]
        requests = [
            (game * 4 + actor, env, observation)
            for game, env in enumerate(games)
            if not env.done()
            for actor, observation in observations[game].items()
        ]
        pending = []
        for name, policy in WORKER_POLICIES.items():
            policy_requests = [
                request
                for request in requests
                if (request[0] % 4 == tasks[request[0] // 4][2])
                == (name == "new")
            ]
            if policy_requests:
                policy.send_requests(policy_requests)
                pending.append((policy, policy_requests))
        # Both frozen policies can construct features and infer concurrently.
        for policy, policy_requests in pending:
            for request, action in zip(
                policy_requests,
                policy.receive_actions(policy_requests),
                strict=True,
            ):
                game, actor = divmod(request[0], 4)
                choices[game][actor] = action
        for game, env in enumerate(games):
            if not env.done():
                observations[game] = env.step(choices[game])
    results = []
    for env, (root, seed, seat) in zip(games, tasks, strict=True):
        replay_path = f"replays/{seed}-{seat}.jsonl.gz"
        sampled = WORKER_POLICIES["new"].stochastic
        events = env.mjai_log
        if sampled:
            records = [
                sample
                for policy in WORKER_POLICIES.values()
                for sample in policy.samples[len(results)]
            ]
            if not records or events[-1]["type"] != "end_game":
                raise ValueError("Missing match samples")
            events[-1] = dict(events[-1], policy_samples=records)
        with gzip.open(root / replay_path, "wt", compresslevel=3) as stream:
            for event in events:
                stream.write(json.dumps(event) + "\n")
        ranks = list(env.ranks())
        results.append(
            {
                "format": MATCH_FORMAT,
                "seed": seed,
                "new_seats": [seat],
                "replay": replay_path,
                "sampled": sampled,
                "ranks": ranks,
                "scores": list(env.scores()),
                "rank_points": outcomes.saint3_jade_south(
                    env.scores(), ranks
                ).tolist(),
                "behavior": hand_behavior(env.mjai_log),
            }
        )
    return results


def publish_summary(root, results, bootstrap_seed):
    manifest = match_manifest(root)
    comparison = summarize(
        results, bootstrap_seed, stopping=manifest.get("stopping")
    )
    if comparison is not None:
        summary = root / "summary.json.partial"
        summary.write_text(json.dumps(comparison, indent=2))
        summary.replace(root / "summary.json")
    values = {
        "progress/completed_games": len(results),
        "progress/percent": 100 * len(results) / manifest["games"],
    }
    if comparison is not None:
        for side, metrics in comparison["models"].items():
            values.update(
                {
                    f"{side}/{key}": value
                    for key, value in metrics.items()
                    if value is not None
                }
            )
        for key, value in comparison["new_minus_old"].items():
            if value is None:
                continue
            values[f"difference/{key}"] = value
            values[f"difference/{key}_lower"] = comparison["paired_bounds"][
                key
            ][0]
            values[f"difference/{key}_upper"] = comparison["paired_bounds"][
                key
            ][1]
    reporting.write_metrics(
        root, stage="evaluation", step=len(results), metrics=values
    )
    return comparison


def summarize_replays(root):
    """Refresh retained match summaries without exporting or playing games."""
    root = pathlib.Path(root)
    manifest = match_manifest(root)
    results = completed_games(
        root,
        scheduled_games(
            manifest["seed"], manifest["games"], manifest.get("training_seed")
        ),
    )
    return publish_summary(root, results, manifest["seed"])


def merge_parts(parts, output, seed, games, *, complete=False):
    """Publish one match from disjoint host runs with identical policies.

    Live snapshots may contain unfinished JSON lines and missing host
    manifests. Finalization requires every requested seat and replay.
    """
    requested = scheduled_games(seed, games)
    root = pathlib.Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "evaluation.json").exists():
        match_manifest(root)
    manifests = []
    results = {}
    for part in map(pathlib.Path, parts):
        if not (part / "evaluation.json").exists():
            if complete:
                raise ValueError("Missing evaluation host manifest")
            continue
        manifest = match_manifest(part)
        host_games = scheduled_games(
            manifest["seed"], manifest["games"], manifest.get("training_seed")
        )
        if not host_games <= requested:
            raise ValueError("Host range is outside the requested evaluation")
        manifests.append(manifest)
        if {
            key: value
            for key, value in manifest.items()
            if key not in ("seed", "games")
        } != {
            key: value
            for key, value in manifests[0].items()
            if key not in ("seed", "games")
        }:
            raise ValueError("Evaluation hosts used different policies")
        path = part / "games.jsonl"
        raw = path.read_bytes() if path.exists() else b""
        for line in raw[: raw.rfind(b"\n") + 1].splitlines():
            row = json.loads(line)
            key = match_key(row)
            if key not in requested or key in results:
                raise ValueError("Overlapping or unexpected evaluation game")
            if row["replay"] != f"replays/{key[0]}-{key[1]}.jsonl.gz":
                raise ValueError("Evaluation replay does not match its game")
            if key not in host_games:
                raise ValueError("Game is outside its host's seed range")
            results[key] = row
            if complete:
                events = match_replay(part / row["replay"])
                if not events or events[-1]["type"] != "end_game":
                    raise ValueError("Incomplete evaluation replay")
                destination = root / row["replay"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(part / row["replay"], destination)
    if complete and results.keys() != requested:
        raise ValueError("Evaluation is missing requested games")
    if not manifests:
        return 0
    (root / "evaluation.json").write_text(
        json.dumps({**manifests[0], "seed": seed, "games": games}, indent=2)
        + "\n"
    )
    rows = [row for _, row in sorted(results.items())]
    pending = root / "games.jsonl.partial"
    pending.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pending.replace(root / "games.jsonl")
    publish_summary(root, rows, seed)
    return len(rows)


def run(args):
    from training import frozen_policy

    requested = scheduled_games(args.seed, args.games)
    root = pathlib.Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    (root / "replays").mkdir(exist_ok=True)
    manifest = {
        "format": MATCH_FORMAT,
        "seed": args.seed,
        "games": args.games,
        "batch_games": args.batch_games,
        "policy_batching": "gpu_pad8_except_single",
        "frozen_policy_randomness": "wall_actor_event_phase",
        "saved_models": {
            name: {
                str(path.relative_to(model_path)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sorted(pathlib.Path(model_path).rglob("*"))
                if path.is_file()
            }
            for name, model_path in (("new", args.new), ("old", args.old))
        },
    }
    if args.q_greedy:
        manifest["q_greedy"] = True
    if args.stochastic:
        manifest["temperature"] = sampling.TEMPERATURE
    manifest_path = root / "evaluation.json"
    if (
        manifest_path.exists()
        and json.loads(manifest_path.read_text()) != manifest
    ):
        raise ValueError("Evaluation settings changed; use a fresh output")
    results = completed_games(root, requested)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    publish_summary(root, results, args.seed)
    completed = {(row["seed"], *row["new_seats"]) for row in results}
    tasks = [(root, seed, seat) for seed, seat in sorted(requested - completed)]
    if not tasks:
        return
    for name, model_path in (("new", args.new), ("old", args.old)):
        path = root / name
        if not path.exists():
            source = frozen_policy.source_directory(model_path)
            frozen_policy.freeze_source(source.parent, path / "source")
            # Freeze adjacent packages used by the export's own worker.
            if (source.parent.parent / "log_dataset").is_dir():
                frozen_policy.freeze_source(
                    source.parent.parent / "log_dataset",
                    path / "log_dataset",
                )
            frozen_policy.freeze_source(
                pathlib.Path(model_path), path / "saved_model"
            )
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    devices = context.Queue()
    for worker in range(args.workers):
        devices.put(
            args.devices.split(",")[worker % len(args.devices.split(","))]
        )
    batches = [
        tasks[begin : begin + args.batch_games]
        for begin in range(0, len(tasks), args.batch_games)
    ]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        initializer=start_worker,
        initargs=(root, devices, args.stochastic, args.q_greedy),
    ) as executor:
        batches = iter(batches)
        pending = {
            executor.submit(play_games, batch)
            for batch in itertools.islice(batches, 2 * args.workers)
        }
        while pending:
            finished, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in finished:
                completed = future.result()
                with (root / "games.jsonl").open("a") as stream:
                    for row in completed:
                        stream.write(json.dumps(row) + "\n")
                results.extend(completed)
                publish_summary(root, results, args.seed)
                print(
                    f"games={len(results)}/{args.games} "
                    f"elapsed_seconds={time.monotonic() - started:.3f}",
                    flush=True,
                )
            pending.update(
                executor.submit(play_games, batch)
                for batch in itertools.islice(batches, len(finished))
            )
    devices.close()
    devices.join_thread()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stochastic", action="store_true")
    mode.add_argument("--q-greedy", action="store_true")
    parser.add_argument("--new", required=True)
    parser.add_argument("--old", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--devices", default="-1", help="Comma-separated GPU UUIDs; -1 uses CPU"
    )
    parser.add_argument("--batch-games", type=int, default=8)
    arguments = parser.parse_args()
    manifest = pathlib.Path(arguments.output) / "evaluation.json"
    if arguments.seed is None:
        arguments.seed = (
            json.loads(manifest.read_text())["seed"]
            if manifest.exists()
            else secrets.randbits(30)
        )
    if arguments.workers < 1 or arguments.batch_games < 1:
        parser.error("workers and batch-games must be positive")
    run(arguments)


if __name__ == "__main__":
    main()
