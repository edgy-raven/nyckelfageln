# Source setup

Use Linux with Python 3.13, Rust 1.92 or newer, a C++17 compiler and Git.
Clone the source and install its dependencies:

```sh
git clone --branch main --depth 1 \
  https://github.com/edgy-raven/nyckelfageln.git
cd nyckelfageln
python3.13 -m venv .venv
. .venv/bin/activate

python -m log_dataset.prepare_riichienv
python -m pip install ./.build/riichienv
python -m pip install -r requirements.txt
python -m log_dataset.build_native_collection
```

The simulator wheel and collector use the same pinned source and patch.
Both build commands manage their source under `.build/riichienv`.

Use weights compatible with the model architecture. Start with the
[dataset guide](log_dataset/README.md), then follow the
[training guide](training/README.md) to train and evaluate a checkpoint.

## Source patches

Prepare a separate source snapshot with the selected patches in order.
An empty list produces the base recipe.

```sh
python -m training.patch_set . /path/to/run/source \
  /path/to/first.patch /path/to/second.patch
```

The command includes current tracked and untracked source files, respects
Git exclusions, and records source, patch and final file hashes in
`patch-set.json`. Every patch must apply cleanly. A failed patch leaves the
destination absent, and an existing destination is rejected.
Symlinks retain their link targets, which are hashed as link text.

Build the native extension inside the snapshot before running its commands.
Select recipe variants through patches. Runtime arguments specify inputs,
outputs, hardware placement and workload sizes.
