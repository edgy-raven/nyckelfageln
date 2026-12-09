# Hand analysis

[shanten.py](../shanten.py) exposes the C++ hand-analysis routines to Python.
Standard-hand shanten uses vendored Nyanten tables; the local wrapper adds
seven pairs, thirteen orphans, improving tiles and bounded completion searches.
The family and minimum entry points share the same calculation. The family
entry point returns all three distances. The minimum path skips special forms
when standard shanten is already tenpai or complete, or when the concealed
hand is too short for either special form. The standard-only entry point
queries Nyanten directly.
[yaku_shanten.cpp](yaku_shanten.cpp) calculates tanyao, flush and outside-hand
distances.

## Build

The [native feature engine](../native_collection/README.md) compiles these
C++ calculations into the same extension that the Python hand-analysis
functions call. Build it from the repository root:

```sh
python -m log_dataset.build_native_collection
```

## Source and license

The six headers under `vendor/nyanten/standard/` come unchanged from
[Cryolite/nyanten](https://github.com/Cryolite/nyanten), commit
`581aa72ce53e0ffeb0ef8d1ed14df2521ca5fb9b`. The source archive SHA-256 is
`9c77ad73c09785d7cc28624a96d7645f2476028bd1d77ca5d9b0f9790232cb46`.

The generated lookup tables are required source headers. Preserve them and the
[upstream license notice](vendor/LICENSE.md). Upstream's separately named GPL
test files are not included in this vendored subset.
