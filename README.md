# Nyckelfågeln (ねじまき鳥)

Nyckelfågeln is a four-player riichi mahjong model.
It predicts legal actions, hidden-hand properties and hand settlements from
the information available to a player. This repository contains the model,
dataset tools, training and evaluation workflows, and release metadata.

## v2.0

The [v2.0 release](https://github.com/edgy-raven/nyckelfageln/releases/tag/v2.0)
includes the SavedModel, training weights and matching source. A frozen
teacher scores recorded decisions for weighted imitation.

## Start here

| Task | Guide |
| --- | --- |
| Install dependencies | [Source setup](SETUP.md) |
| Build the training container | [Docker](docker/README.md) |
| Download and verify weights | [Weights](weights/README.md) |
| Prepare recorded games | [Datasets](log_dataset/README.md) |
| Train a model | [Training](training/README.md) |
| Export and compare models | [Evaluation](training/EVALUATION.md) |
| Understand predictions and constraints | [Model](model/README.md) |

## Repository map

| Directory | Owns |
| --- | --- |
| `model/` | Network, losses, inference and export |
| `log_dataset/` | Source games, features, labels and native simulator integration |
| `training/` | Q-weighted imitation, duplicate replay and evaluation |
| `weights/` | Release metadata and checksums |
| `tests/` | Unit tests |
| `benchmarks/` | Optional performance measurements |
| `docker/` | Reproducible training environment |

## Development

After [setup](SETUP.md), run the correctness checks:

```sh
python -m pip install pytest
python -m pytest
```

See [tests](tests/README.md) for test coverage and conventions.
Release weights include their matching source;
follow the [weights guide](weights/README.md) to use them.
