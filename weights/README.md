# Pretrained weights

| Release | Download |
| --- | --- |
| v2 (latest) | [v2 release assets](https://github.com/edgy-raven/nyckelfageln/releases/tag/v2) |
| v1.3 | [v1.3 release assets](https://github.com/edgy-raven/nyckelfageln/releases/tag/v1.3) |

Use the matching source bundled with each release. The development branch
may use a different architecture and input contract.

## Download and verify v2

Run these commands in a directory outside the source checkout:

```sh
curl -fLO https://github.com/edgy-raven/nyckelfageln/releases/download/v2/nejimakidori-v2-expert-r1-20261119.tar.gz
curl -fLO https://github.com/edgy-raven/nyckelfageln/releases/download/v2/SHA256SUMS
sha256sum -c SHA256SUMS
tar -xzf nejimakidori-v2-expert-r1-20261119.tar.gz
```

## Contents

| Path | Purpose |
| --- | --- |
| `saved_model/` | TensorFlow SavedModel for prediction and evaluation |
| `final.weights.h5` | Training weights; no optimizer state |
| `source/` | Source matching the model and native input contract |
| `manifest.json` | Model identity and included-file checksums |
| `export-verification.json` | Export validation results |
| `evaluation.json` | v2 comparison results and paired uncertainty bounds |

Follow [source setup](../SETUP.md) in the bundled source to use the release.
The committed [manifest](manifest.json) and [checksum](SHA256SUMS) describe
that archive. For further training, use architecture-compatible weights with
`--initial`; see the [training guide](../training/README.md).
