"""CPU-only test execution and shared recorded decision fixtures."""

import os
import sys

import pytest

# Set before collecting modules that import TensorFlow or numerical libraries.
os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    TF_NUM_INTRAOP_THREADS="2",
    TF_NUM_INTEROP_THREADS="2",
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
)


@pytest.fixture(autouse=True)
def release_model_graphs():
    yield
    if "tensorflow" in sys.modules:
        sys.modules["tensorflow"].keras.backend.clear_session()
