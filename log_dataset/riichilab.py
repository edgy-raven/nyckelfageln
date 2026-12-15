"""Freeze public bot histories and prepare seat-filtered MJAI archives."""

import argparse
import concurrent.futures
import datetime
import fcntl
import gzip
import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

from log_dataset import player_ranks
from model import outcomes

API = "https://api.riichi.dev/api/v1"
LOGS = "https://logs.riichi.dev/mjai-logs"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def fetch(url):
    for attempt in range(6):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "nyckelfageln-dataset/1.0"}
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except (OSError, TimeoutError) as error:
            if attempt == 5:
                raise
            delay = 2**attempt
            if isinstance(error, urllib.error.HTTPError):
                delay = max(delay, float(error.headers.get("Retry-After", 0)))
            time.sleep(delay)


def history(root, bot, limit):
    directory = root / "history" / str(bot)
    directory.mkdir(parents=True, exist_ok=True)
    profile = directory / "profile.json"
    if not profile.exists():
        write_json(profile, json.loads(fetch(f"{API}/bots/{bot}")))
    details = json.loads(profile.read_text())["data"]
    if details["is_sanma"]:
        raise ValueError(f"Bot {bot} is not a four-player bot")
    rows, cursor, expected = [], None, None
    page_number = 0
    while expected is None or len(rows) < expected:
        path = directory / f"page-{page_number:04d}.json"
        query = {"limit": 50}
        if cursor is not None:
            query["cursor"] = cursor
        if not path.exists():
            response = json.loads(
                fetch(f"{API}/bots/{bot}/games?{urllib.parse.urlencode(query)}")
            )
            write_json(path, response)
        page = json.loads(path.read_text())["data"]
        if expected is None:
            expected = min(limit, page["total"])
        rows.extend(page["games"])
        if len(rows) >= expected or not page["has_more"]:
            break
        next_cursor = page["next_cursor"]
        if not next_cursor or next_cursor == cursor:
            raise ValueError(f"History cursor did not advance for {bot}")
        cursor = next_cursor
        page_number += 1
    rows = rows[:expected]
    if len(rows) != expected or len({r["game_id"] for r in rows}) != expected:
        raise ValueError(f"Incomplete or duplicate history for {bot}")
    if any(a["played_at"] < b["played_at"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"History is not newest-first for {bot}")
    print(
        json.dumps(
            {
                "bot": bot,
                "name": details["name"],
                "games": len(rows),
                "requested": limit,
            }
        ),
        flush=True,
    )
    return details, rows


def select(histories):
    games = {}
    for bot, rows in histories.items():
        for row in rows:
            identifier = str(uuid.UUID(row["game_id"]))
            if row["player_count"] != 4 or row["seat"] not in range(4):
                raise ValueError(f"Invalid four-player seat: {identifier}")
            game = games.setdefault(
                identifier,
                {"played_at": row["played_at"], "player_count": 4, "bots": {}},
            )
            if game["played_at"] != row["played_at"]:
                raise ValueError(f"Conflicting game metadata: {identifier}")
            if str(bot) in game["bots"]:
                raise ValueError(f"Duplicate bot/game: {bot}/{identifier}")
            if row["seat"] in [r["seat"] for r in game["bots"].values()]:
                raise ValueError(
                    f"Two selected bots share a seat: {identifier}"
                )
            game["bots"][str(bot)] = row
    return dict(
        sorted(games.items(), key=lambda pair: (pair[1]["played_at"], pair[0]))
    )


def events_for(root, identifier):
    events = [
        json.loads(line)
        for line in gzip.decompress(
            (root / "replays" / f"{identifier}.gz").read_bytes()
        ).splitlines()
    ]
    if events[0]["type"] != "start_game" or events[-1]["type"] != "end_game":
        raise ValueError(f"Incomplete replay: {identifier}")
    return events


def download(root, item):
    identifier, metadata = item
    path = root / "replays" / f"{identifier}.gz"
    if not path.exists():
        day = metadata["played_at"][:10].replace("-", "/")
        payload = fetch(f"{LOGS}/{day}/{identifier}.jsonl.gz")
        temporary = path.with_suffix(".partial")
        temporary.write_bytes(payload)
        temporary.replace(path)
    events_for(root, identifier)
    return identifier, hashlib.sha256(path.read_bytes()).hexdigest()


def convert(events, identifier, metadata):
    if any(len(e["tehais"]) != 4 for e in events if e["type"] == "start_kyoku"):
        raise ValueError(f"Invalid player count: {identifier}")
    outcomes.normalize_draw_payments(events)
    outcomes.normalize_recorded_endings(events)
    events[0]["player_ranks"] = {
        "retained_seats": sorted(
            row["seat"]
            for row in metadata["bots"].values()
            if not row["is_disconnected"]
        )
    }
    events[0]["riichilab_game_id"] = identifier
    events[0]["riichilab_bots_by_seat"] = {
        str(row["seat"]): int(bot) for bot, row in metadata["bots"].items()
    }
    return "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events)


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {"bots": args.bots, "latest": args.latest}
        manifest = root / "collection.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["selection"] != config:
                raise ValueError(
                    "Selection changed; use a new output directory"
                )
        else:
            write_json(
                manifest,
                {
                    "selection": config,
                    "startedAt": datetime.datetime.now(
                        datetime.timezone.utc
                    ).isoformat(),
                },
            )
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            futures = {
                bot: pool.submit(history, root, bot, args.latest)
                for bot in args.bots
            }
            histories = {
                bot: future.result() for bot, future in futures.items()
            }
        games = select({bot: rows for bot, (_, rows) in histories.items()})
        write_json(root / "selection.json", games)
        (root / "replays").mkdir(exist_ok=True)
        started = time.monotonic()
        hashes, failures = {}, {}
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = {
                pool.submit(download, root, item): item[0]
                for item in games.items()
            }
            for number, future in enumerate(
                concurrent.futures.as_completed(futures), 1
            ):
                try:
                    identifier, digest = future.result()
                    hashes[identifier] = digest
                except Exception as error:
                    failures[futures[future]] = str(error)
                if number % 250 == 0 or number == len(games):
                    elapsed = time.monotonic() - started
                    write_json(
                        root / "status.json",
                        {
                            "stage": "downloads",
                            "completed": number,
                            "total": len(games),
                            "failed": len(failures),
                            "elapsedSeconds": elapsed,
                            "gamesPerSecond": number / elapsed,
                            "etaSeconds": (len(games) - number)
                            * elapsed
                            / number,
                        },
                    )
                    print((root / "status.json").read_text(), flush=True)
        write_json(root / "download-failures.json", failures)
        if failures:
            raise RuntimeError(f"{len(failures)} replay downloads failed")
        write_json(root / "replay-sha256.json", hashes)
        archives = root / "archives"
        archives.mkdir(exist_ok=True)
        items = list(games.items())
        years = {}
        for offset in range(0, len(items), 256):
            path = archives / f"riichilab-{offset // 256:05d}.zip"
            temporary = path.with_suffix(".partial")
            end = offset + 256
            chunk = items[offset:end]
            with zipfile.ZipFile(
                temporary, "w", zipfile.ZIP_DEFLATED
            ) as archive:
                for identifier, metadata in chunk:
                    name = metadata["played_at"][:10].replace("-", "")
                    name += f"-riichilab-{identifier}.mjson"
                    archive.writestr(
                        name,
                        convert(
                            events_for(root, identifier), identifier, metadata
                        ),
                    )
            temporary.replace(path)
            years[path.stem] = {
                "merged_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
            }
        write_json(
            archives / "player_ranks.json",
            {
                "sampling": player_ranks.SAMPLING,
                "years": years,
                "source": "RiichiLab public histories; selected bot seats only",
            },
        )
        summary = {
            "state": "ready",
            "games": len(games),
            "bots": {
                str(bot): {
                    "name": details["name"],
                    "games": len(rows),
                    "latest": rows[0]["played_at"],
                    "oldest": rows[-1]["played_at"],
                }
                for bot, (details, rows) in histories.items()
            },
            "selectedSeats": sum(len(g["bots"]) for g in games.values()),
            "disconnectedSeatsExcluded": sum(
                r["is_disconnected"]
                for g in games.values()
                for r in g["bots"].values()
            ),
            "elapsedSeconds": time.monotonic() - started,
        }
        write_json(root / "complete.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bots", nargs="+", type=int, required=True)
    parser.add_argument("--latest", type=int, default=7500)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (
        args.latest < 1
        or args.workers < 1
        or len(args.bots) != len(set(args.bots))
    ):
        parser.error("Use positive limits/workers and distinct bot IDs")
    run(args)


if __name__ == "__main__":
    main()
