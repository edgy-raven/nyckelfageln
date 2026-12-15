# Tests

After [setup](../SETUP.md), install pytest and run:

```sh
python -m pip install pytest
python -m pytest
python -m pytest tests/test_sampling.py
python -m pytest -k settlement
```

Tests exercise numerical results, legality, scoring, feature semantics,
loss gradients, sampling predicates and record handling with small inputs.
Recorded round fixtures retain regressions for riichi deposits, aborted
rounds, kan and liability payments. Tests run on CPU with two numerical
library threads.

Keep inputs and expected results visible in each test. Use real calculations;
use focused lifecycle checks for stage handoff and cooperative-stop boundaries.
Avoid assertions that merely repeat implementation details.

Performance measurements are separate: [benchmarks](../benchmarks/README.md).

Recorded sampling tests run actual record decoding and category predicates;
only the external dataset reader is substituted. Scenarios cover natural/focus
alternation, priority/shortages, South-4 decisions, legal improving calls,
sparse-call replica tails, missing-focus failure and early prefetch shutdown.
Schedule tests check checkpoint lineage, disjoint pass/stream seed ranges and
failure preventing the next stage. The mirror test checks its analytic optimum
and detached targets rather than implementation-specific helper structure.
