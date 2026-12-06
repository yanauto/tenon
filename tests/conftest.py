from __future__ import annotations

import os
import sys

import pytest

COLAB_GPU_ENV_VAR = "TENON_ALLOW_COLAB_GPU_TESTS"


def _colab_gpu_tests_allowed() -> bool:
    return os.environ.get(COLAB_GPU_ENV_VAR) == "1"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _colab_gpu_tests_allowed():
        return
    skip_marker = pytest.mark.skip(
        reason=(
            "colab_gpu tests run exclusively on Google Colab GPU — NEVER on local Mac "
            f"(set {COLAB_GPU_ENV_VAR}=1 on Colab VM only)"
        )
    )
    for item in items:
        if "colab_gpu" in item.keywords:
            item.add_marker(skip_marker)


@pytest.fixture(autouse=True)
def _forbid_local_torch_gpu_execution() -> None:
    # Enforce zero local PyTorch model/accelerator execution on Mac during unit test runs.
    if _colab_gpu_tests_allowed():
        return
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_initialized", None)):
        assert not cuda.is_initialized(), "CUDA execution is forbidden in local unit tests"
    mps = getattr(torch_mod, "mps", None)
    if mps is not None and callable(getattr(mps, "current_allocated_memory", None)):
        try:
            assert mps.current_allocated_memory() == 0, (
                "MPS model execution is forbidden on local Mac — run on Colab GPU instead"
            )
        except RuntimeError:
            pass
