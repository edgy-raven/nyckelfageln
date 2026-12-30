# CPU performance comparison

These measurements are optional and never run as part of pytest. Record a
baseline on a known-good checkout and compare on the same machine/environment:

```sh
python -m benchmarks.performance --baseline /tmp/model-performance.json --record-baseline
python -m benchmarks.performance --baseline /tmp/model-performance.json
```

The comparison measures warmed feature extraction, native collection and
batched inference. It reports medians and rejects regressions above 25% against
the explicitly supplied baseline. Keep result files outside the repository.

## Recorded GPU training

Run `python -m benchmarks.training --help` for the single-rank and distributed
training benchmark. It uses the recorded sampler, the same compiled network
and the same diagnostics cadence as training. Supply a scored QT4
archive or probe with `--replay` for the initial match fit.
Imitation reports full diagnostics on the first update and every 32nd update.
Allow both imitation graphs to compile before timing. Use a multiple of 32
timed updates so the timing window includes the regular diagnostic cost.
The holdout panel supplies shapes only.

The batch size is global. Start with 1,024 positions per device and compare
on the same hardware, data, stage, seed and checkpoint. Multiples of 256
per device avoid padding the last parent chunk. Accepted calls have their
own variable row count, so leave memory for call-heavy batches.

After match fitting, the benchmark scans the first eight assigned shards per
worker and samples those same shards to exercise survival Q correction.
Timed training updates exclude the scan. This is a bounded execution check.

Use `--trace-shards N` to change the per-worker limit for a bounded trace
check. Each rank records its eligible and censored counts. Include shards
with real censored decisions when validating the scan.
