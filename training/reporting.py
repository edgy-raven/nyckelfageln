"""Append framework-independent metric observations for run reporting."""

import json
import pathlib
import time


def write_metrics(root, *, stage, step, metrics, **context):
    """Write a report on the loop's shared cumulative position clock.

    Stage changes do not reset step. Run constants belong in plan.json.
    """
    row = {
        "time": time.time(),
        "step": int(step),
        "stage": stage,
        **context,
        "metrics": {name: float(value) for name, value in metrics.items()},
    }
    with (pathlib.Path(root) / "metrics.jsonl").open("a+b") as stream:
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                # An interrupted evaluator can resume the same output. Remove
                # only its incomplete trailing record before appending again.
                end = stream.tell()
                while end:
                    start = max(0, end - 65536)
                    stream.seek(start)
                    newline_ix = stream.read(end - start).rfind(b"\n")
                    if newline_ix >= 0:
                        stream.truncate(start + newline_ix + 1)
                        break
                    end = start
                else:
                    stream.truncate(0)
        stream.write(json.dumps(row, allow_nan=False).encode() + b"\n")
