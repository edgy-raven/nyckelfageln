"""Two recorded imitation stages with scored duplicate replay."""

import argparse
import json
import os
import pathlib
import subprocess
import sys

from training import PASSES


def stages(args):
    initial = args.initial
    replay = args.replay
    for i, stage in enumerate(("unweighted", "weighted")):
        output = pathlib.Path(args.output) / stage
        yield [
            sys.executable,
            "-m",
            "training.recorded",
            "--stage",
            stage,
            "--data",
            args.data,
            "--initial",
            initial,
            "--replay",
            replay,
            "--output",
            str(output),
            "--seed",
            str(args.seed + 100 * i),
            "--batch-size",
            str(args.batch_size),
        ]
        initial = str(output / "final.weights.h5")
        replay = str(output / f"replay-{PASSES}.gz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "replay", "output"):
        parser.add_argument("--" + name, required=True)
    for name in ("batch-size", "seed"):
        parser.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("Batch size must be positive")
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
                    "acceptance": "Duplicate ST3 difference vs champion",
                },
                indent=2,
            )
            + "\n"
        )
    for command in commands:
        subprocess.run(command, check=True)
        output = pathlib.Path(command[command.index("--output") + 1])
        if not (output / "training-complete.json").exists():
            break


if __name__ == "__main__":
    main()
