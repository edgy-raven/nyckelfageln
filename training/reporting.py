"""Append metric observations and measure current-stage throughput."""

import collections
import json
import pathlib
import time


def write_metrics(root, *, stage, step, metrics, **context):
    """Append a caller-supplied stage clock and its measured metrics."""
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


class Throughput:
    """Rolling position rate and current-stage ETA in active seconds."""

    def __init__(self):
        self.samples = collections.deque(maxlen=129)

    def update(self, exposures, elapsed, budget):
        if exposures == 0:
            return {}
        if not self.samples or exposures != self.samples[-1][0]:
            self.samples.append((exposures, elapsed))
        if len(self.samples) < 2:
            return {}
        first, last = self.samples[0], self.samples[-1]
        seconds = last[1] - first[1]
        if seconds <= 0:
            return {}
        rate = (last[0] - first[0]) / seconds
        return {
            "positions_per_second": rate,
            "stage_eta_seconds": max(0, budget - exposures) / rate,
            "throughput_window_updates": len(self.samples) - 1,
        }
