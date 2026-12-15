"""The supported schedule preserves checkpoint lineage and stop boundaries."""

import json
import subprocess
import sys
import types

import pytest

from training import run


def test_stages_use_preceding_weights_distinct_seeds_and_explicit_budgets():
    args = types.SimpleNamespace(
        data="records",
        initial="accepted.weights.h5",
        output="new-run",
        q_passes=3,
        self_play_rounds=4,
        self_play_games_per_round=24,
        batch_size=128,
        seed=941,
    )
    commands = list(run.stages(args))
    assert len(commands) == 4
    used_seeds = set()
    for index, command in enumerate(commands):
        flags = dict(zip(command[3::2], command[4::2]))
        stage_seed = int(flags["--seed"])
        stream_seeds = set(
            range(stage_seed, stage_seed + (3, 10, 10, 1)[index] + 1)
        )
        assert not used_seeds & stream_seeds
        used_seeds.update(stream_seeds)
        assert flags["--initial"] == (
            args.initial
            if index == 0
            else commands[index - 1][commands[index - 1].index("--output") + 1]
            + "/final.weights.h5"
        )
        if index < 3:
            assert flags["--stage"] == ("q", "unweighted", "weighted")[index]
            assert int(flags["--passes"]) == (3, 10, 10)[index]
        else:
            assert flags["--rounds"] == "4"
            assert flags["--games-per-round"] == "24"


def test_failed_or_stopped_stage_never_advances(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--data",
            "records",
            "--initial",
            "accepted.weights.h5",
            "--output",
            str(tmp_path),
            "--q-passes",
            "3",
            "--self-play-rounds",
            "4",
            "--self-play-games-per-round",
            "24",
            "--batch-size",
            "128",
            "--seed",
            "941",
        ],
    )
    invoked = []

    def fail(command, check):
        assert check
        invoked.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(run.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        run.main()
    assert len(invoked) == 1
    assert (
        json.loads((tmp_path / "schedule.json").read_text())[
            "external_policies"
        ]
        == []
    )
