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
avoid mock trainers, subprocess orchestration, whole-model exports and
assertions that repeat internal call order. There is no separate workflow
suite or custom runner.
