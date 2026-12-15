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
