from log_dataset import riichilab_ranks


def test_assigned_dan_sampling_preserves_ranks_and_excludes_disconnects():
    games = {
        str(index): {
            "played_at": "2026-12-13 00:00:00",
            "bots": {
                "580": {"seat": 0, "is_disconnected": index == 8},
                "3": {"seat": 1, "is_disconnected": False},
                "357": {"seat": 2, "is_disconnected": False},
                "245": {"seat": 3, "is_disconnected": False},
            },
        }
        for index in range(9)
    }
    ranks = {"580": 8, "3": 9, "357": 10, "245": 10}
    selected = riichilab_ranks.selection(games, ranks)
    assert sum(0 in r["retained_seats"] for r in selected.values()) == 6
    assert all(r["dan"] == [8, 9, 10, 10] for r in selected.values())
    assert all(set(r["retained_seats"]) >= {1, 2, 3} for r in selected.values())
    assert 0 not in selected["20261213-riichilab-8"]["retained_seats"]
    assert selected == riichilab_ranks.selection(
        dict(reversed(games.items())), ranks
    )
