"""Apply explicit bot dan assignments using the corpus rank sampler."""

import argparse
import collections
import hashlib
import json
import pathlib
import zipfile

from log_dataset import player_ranks


def selection(games, ranks):
    rows = []
    for identifier, game in games.items():
        dan = [None] * 4
        eligible = [None] * 4
        for bot, metadata in game["bots"].items():
            seat = metadata["seat"]
            dan[seat] = ranks[bot]
            if not metadata["is_disconnected"]:
                eligible[seat] = ranks[bot]
        date = game["played_at"][:10].replace("-", "")
        rows.append(
            {
                "game_id": f"{date}-riichilab-{identifier}",
                "dan": eligible,
                "assigned_dan": dan,
            }
        )
    player_ranks.select(rows)
    return {
        row["game_id"]: {
            "dan": row["assigned_dan"],
            "retained_seats": row["seats"],
            "rank_source": "user_assigned_bot_dan",
        }
        for row in rows
    }


def run(corpus, output, ranks):
    games = json.loads((corpus / "selection.json").read_text())
    ranked = selection(games, ranks)
    source = json.loads((corpus / "archives/player_ranks.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "sampling": player_ranks.SAMPLING,
        "source": str(corpus.resolve()),
        "assigned_bot_dan": ranks,
        "disconnected": "excluded before rank sampling",
        "years": {},
    }
    counts = collections.Counter()
    seen = set()
    for path in sorted((corpus / "archives").glob("*.zip")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == source["years"][path.stem]["merged_sha256"]
        destination = output / path.name
        with zipfile.ZipFile(path) as original, zipfile.ZipFile(
            destination, "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for member in original.namelist():
                first, rest = original.read(member).split(b"\n", 1)
                start = json.loads(first)
                game_id = pathlib.Path(member).stem
                assert game_id not in seen
                seen.add(game_id)
                start["player_ranks"] = ranked[game_id]
                for seat in ranked[game_id]["retained_seats"]:
                    counts[str(start["riichilab_bots_by_seat"][str(seat)])] += 1
                archive.writestr(
                    member,
                    json.dumps(start, separators=(",", ":")).encode()
                    + b"\n"
                    + rest,
                )
        summary["years"][path.stem] = {
            "merged_sha256": hashlib.sha256(
                destination.read_bytes()
            ).hexdigest()
        }
    assert seen == ranked.keys()
    summary["retained_bot_seats"] = dict(counts)
    summary["games"] = len(seen)
    (output / "selection.json").write_text(json.dumps(ranked) + "\n")
    (output / "player_ranks.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps({"games": len(seen), "retained_bot_seats": counts}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--ranks", nargs="+", required=True)
    args = parser.parse_args()
    ranks = dict(item.split("=", 1) for item in args.ranks)
    ranks = {bot: int(dan) for bot, dan in ranks.items()}
    if any(dan < 1 or dan > 11 for dan in ranks.values()):
        parser.error("Ranks must be between 1d and Tenhoui (11)")
    run(args.corpus, args.output, ranks)


if __name__ == "__main__":
    main()
