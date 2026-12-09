# Export and evaluation

## Export weights

```sh
python -m model.export \
  --weights /path/to/run/final.weights.h5 --output /path/to/export
```

Export uses a fixed game seed to produce its input probe. It validates finite outputs, normalized distributions and numerical parity
before and after saving.

| Output | Purpose |
| --- | --- |
| `saved_model/` | TensorFlow prediction signatures |
| `source/` | Matching feature and policy source |
| `export-verification.json` | Weight identity and validation results |

Keep the model and source together. The `policy` signature returns five action
heads; the full signature returns the
[serving tensors](../model/ARCHITECTURE.md#savedmodel-interface). Local applications
can use `serve.Predictor`.

## Recorded-action agreement

Compare a policy with the human action and the reference policy’s recorded
greedy action on the reserved validation set:

```sh
python -m training.evaluate_imitation \
  --model /path/to/export/saved_model \
  --data /path/to/expert-data \
  --output /path/to/agreement.json
```

Use `--weights /path/to/checkpoint.weights.h5` instead of `--model` to evaluate
weights with matching source. The evaluator snapshots the checkpoint before
loading it, records its hash and scores the full reserved validation set.

The report contains exact match counts, disagreements, top-1 agreement and
supported-target NLL, overall and by decision type. Call agreement includes
the follow-up discard; branch agreement and discard agreement conditional on
the target's chi/pon are also reported. The full reserved cohort stays fixed across checkpoint comparisons.

## Compare two models

```sh
python -m training.evaluate \
  --new /path/to/export/saved_model \
  --old /path/to/opponent/saved_model \
  --output /path/to/match \
  --games 10000 --seed 941 --workers 1 --devices -1
```

Each policy loads its own frozen feature and action source. Every wall seed
rotates the candidate through all four seats, so the game count must be a
positive multiple of four. Tile-copy aliases and exact policy ties use seeded
randomness keyed by wall, seat, event and decision phase. Neural outputs may
still differ slightly with inference batch shape.

Repeating an unchanged command resumes completed games. Changed model files
or settings require a new output directory. Use independent seeds for later
checkpoint comparisons.

| Output | Contents |
| --- | --- |
| `evaluation.json` | Model identities, rule format and seed range |
| `games.jsonl` and `replays/` | Completed game results and MJAI replays |
| `summary.json` | Placements, scores, ST3, hand behavior and paired bootstrap intervals |
| `metrics.jsonl` | Timestamped progress and comparison metrics |

Summaries include complete four-seat groups only. `new` identifies the
candidate and `old` its opponents. Metric rows use stage `evaluation` and
completed games as their step. Lower training loss or higher action agreement alone does not
establish stronger play.

Hand behavior reports accepted-riichi, win and deal-in rates per completed
seat-hand, plus win and deal-in rates conditional on accepted riichi. Multiple
ron counts one deal-in for the discarder. The `behavior_counts` entry retains
each model's denominators and event counts; `models`, `new_minus_old` and
`paired_bounds` include the five rates. Rates pool counts across complete
four-seat groups, and confidence intervals resample whole wall-seed groups.
No accepted riichi means a null conditional rate, not zero.

Recompute these statistics for retained matches without playing new games:

```python
from training import evaluate

evaluate.summarize_replays("/path/to/match")
```

This reads completed replays, atomically replaces `summary.json` and appends
one evaluation metric observation. Original game results remain unchanged.

### Distributed match collection

Assign disjoint seed ranges to workers and keep each seed's four rotations
together. Use identical model, opponent and adapter files throughout.
`evaluate.merge_parts()` combines complete result lines from the worker
outputs. Finalization checks every requested seed/seat and replay, then copies
the replays into the merged match directory for training.

## External reference policy

The evaluator accepts an external reference policy checkpoint (`.pth`, or a
ZIP containing one checkpoint):

```sh
python -m training.evaluate \
  --new /path/to/export/saved_model \
  --old /path/to/reference-checkpoint.zip \
  --reference-source /path/to/reference-source \
  --output /path/to/reference-match \
  --games 4 --seed 941 --workers 1 --devices -1
```

Install PyTorch in the evaluation environment. Use reference policy commit
`0cff2b52982be5b1163aa9a62fb01f03ce91e0d2` and its matching `libriichi` extension.
Build with the same Python interpreter:

```sh
git clone https://github.com/Equim-chan/Mortal.git /path/to/reference-source
git -C /path/to/reference-source checkout 0cff2b52982be5b1163aa9a62fb01f03ce91e0d2
cd /path/to/reference-source
PYO3_PYTHON="$(command -v python)" cargo build --release --locked --lib -p libriichi
python - <<'PY'
import pathlib
import shutil
import sysconfig

shutil.copy2(
    "target/release/libriichi.so",
    pathlib.Path(sysconfig.get_paths()["platlib"]) / "libriichi.so",
)
PY
```

The reference policy receives each seat's private MJAI event stream, loads its checkpoint
strictly and uses greedy legal-action selection with the upstream win guard.
The reference policy’s source and weights remain external dependencies with their own
licenses. The match output records their identities for reproducibility.

Every match uses duplicate South rules. Each wall seed runs the candidate
once in each seat against three opponents. Ordinary draws follow per-seat
queues, replacement draws use a shared queue, and 14 tiles remain reserved
at exhaustion. Calls preserve the next ordinary draw for each other seat.

The evaluator, resumed runs, merged host results and replay summaries require
`riichienv_duplicate_south`. The start-game event records `"duplicate": true`.
Training consumes one indexed replay for each seed and candidate-seat pair.

Start with four games. CPU inference uses `--devices -1`; a comma-separated
GPU UUID list selects GPU workers. `--batch-games` controls concurrent games.
Measure full-game throughput and memory before increasing concurrency.

## Evaluate a training checkpoint

`python -m training.checkpoint_match` exports the checkpoint under
`OUTPUT/policy/` and runs its comparison under `OUTPUT/matches/`. An existing
export must match the checkpoint hash. The
[training runner](corrections/README.md#run) accepts this command as a JSON
argument list.
The checkpoint command uses the same duplicate South rules for every opponent.
