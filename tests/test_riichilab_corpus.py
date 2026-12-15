import json
import uuid

import pytest

from log_dataset import riichilab


def row(identifier, seat, disconnected=False):
    return {
        "game_id": str(uuid.UUID(int=identifier)),
        "played_at": "2026-12-13 00:00:00",
        "player_count": 4,
        "seat": seat,
        "is_disconnected": disconnected,
    }


def test_shared_games_keep_only_selected_seats():
    first = row(1, 0)
    second = row(1, 2, True)
    games = riichilab.select({580: [first], 357: [second]})
    assert len(games) == 1
    metadata = next(iter(games.values()))
    events = [{"type": "start_game"}, {"type": "end_game"}]
    text = riichilab.convert(events, first["game_id"], metadata)
    start = json.loads(text.splitlines()[0])
    assert start["player_ranks"]["retained_seats"] == [0]
    assert start["riichilab_bots_by_seat"] == {"0": 580, "2": 357}


def test_conflicting_seats_and_duplicate_history_are_rejected():
    with pytest.raises(ValueError, match="share a seat"):
        riichilab.select({580: [row(1, 0)], 3: [row(1, 0)]})
    with pytest.raises(ValueError, match="Duplicate bot/game"):
        riichilab.select({580: [row(1, 0), row(1, 0)]})


def test_frozen_pagination_resumes_and_honors_history_shortfall(tmp_path):
    directory = tmp_path / "history" / "580"
    directory.mkdir(parents=True)
    riichilab.write_json(
        directory / "profile.json",
        {"data": {"name": "Mortal", "is_sanma": False}},
    )
    for number, rows in enumerate(([row(2, 0)], [row(1, 0)])):
        riichilab.write_json(
            directory / f"page-{number:04d}.json",
            {
                "data": {
                    "total": 2,
                    "games": rows,
                    "has_more": number == 0,
                    "next_cursor": "older" if number == 0 else None,
                }
            },
        )
    _, rows = riichilab.history(tmp_path, 580, 7500)
    assert [r["game_id"] for r in rows] == [
        row(2, 0)["game_id"],
        row(1, 0)["game_id"],
    ]
    _, rows = riichilab.history(tmp_path, 580, 1)
    assert len(rows) == 1
