"""Q warm-up → unweighted → weighted → self-play training schedule."""

import argparse
import json
import os
import pathlib
import subprocess
import sys


def stages(args):
    initial = args.initial
    seed = args.seed
    for stage, passes in (
        ("q", args.q_passes),
        ("unweighted", 10),
        ("weighted", 10),
    ):
        output = str(pathlib.Path(args.output) / stage)
        yield [
            sys.executable,
            "-m",
            "training.recorded",
            "--stage",
            stage,
            "--passes",
            str(passes),
            "--data",
            args.data,
            "--initial",
            initial,
            "--output",
            output,
            "--seed",
            str(seed),
            "--batch-size",
            str(args.batch_size),
        ]
        initial = str(pathlib.Path(output) / "final.weights.h5")
        # Each pass uses seed+p for natural and seed+p+1 for focus.
        seed += passes + 1
    yield [
        sys.executable,
        "-m",
        "training.play",
        "--initial",
        initial,
        "--output",
        str(pathlib.Path(args.output) / "self-play"),
        "--seed",
        str(seed),
        "--batch-size",
        str(args.batch_size),
        "--rounds",
        str(args.self_play_rounds),
        "--games-per-round",
        str(args.self_play_games_per_round),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--q-passes",
        type=int,
        required=True,
        help="Recorded exposure passes for Q initialization warm-up",
    )
    for name in (
        "self-play-rounds",
        "self-play-games-per-round",
        "batch-size",
        "seed",
    ):
        parser.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args()
    if (
        min(
            args.q_passes,
            args.self_play_rounds,
            args.self_play_games_per_round,
            args.batch_size,
        )
        <= 0
    ):
        parser.error("Stage budgets and batch size must be positive")
    root = pathlib.Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    commands = list(stages(args))
    rank = (
        json.loads(os.environ.get("TF_CONFIG", "{} "))
        .get("task", {})
        .get("index", 0)
    )
    if rank == 0:
        (root / "schedule.json").write_text(
            json.dumps(
                {
                    "stages": commands,
                    "external_policies": [],
                    "acceptance": (
                        "human judgment; completion is not a strength verdict"
                    ),
                },
                indent=2,
            )
            + "\n"
        )
    for command in commands:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
