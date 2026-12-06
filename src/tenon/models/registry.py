from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tenon.core.interfaces import ModelAdapter
from tenon.models.qwen4 import Qwen4Adapter
from tenon.models.qwen38 import Qwen38Adapter

AdapterFactory = Callable[..., ModelAdapter]

_REGISTRY: dict[str, AdapterFactory] = {
    "qwen38-27b": lambda **kw: Qwen38Adapter(repo_id="Qwen/Qwen3.8-27B", **kw),
    "qwen/qwen3.8-27b": lambda **kw: Qwen38Adapter(repo_id="Qwen/Qwen3.8-27B", **kw),
    "qwen38-27b-fp8": lambda **kw: Qwen38Adapter(repo_id="Qwen/Qwen3.8-27B-FP8", **kw),
    "qwen/qwen3.8-27b-fp8": lambda **kw: Qwen38Adapter(repo_id="Qwen/Qwen3.8-27B-FP8", **kw),
    "qwen4-35b-a3b": lambda **kw: Qwen4Adapter(repo_id="Qwen/Qwen4-35B-A3B", **kw),
    "qwen/qwen4-35b-a3b": lambda **kw: Qwen4Adapter(repo_id="Qwen/Qwen4-35B-A3B", **kw),
    "qwen4-35b-a3b-fp8": lambda **kw: Qwen4Adapter(repo_id="Qwen/Qwen4-35B-A3B-FP8", **kw),
    "qwen/qwen4-35b-a3b-fp8": lambda **kw: Qwen4Adapter(repo_id="Qwen/Qwen4-35B-A3B-FP8", **kw),
}


def register_adapter(name: str, factory: AdapterFactory) -> None:
    _REGISTRY[name.strip().lower()] = factory


def list_adapters() -> list[str]:
    return sorted({"qwen38-27b", "qwen38-27b-fp8", "qwen4-35b-a3b", "qwen4-35b-a3b-fp8"})


def get_adapter(model_name_or_repo: str, **kwargs: Any) -> ModelAdapter:
    key = model_name_or_repo.strip().lower()
    if key in _REGISTRY:
        return _REGISTRY[key](**kwargs)
    if "qwen4" in key:
        return Qwen4Adapter(repo_id=model_name_or_repo, **kwargs)
    if "qwen3.8" in key or "qwen3_5" in key or "qwen38" in key:
        return Qwen38Adapter(repo_id=model_name_or_repo, **kwargs)
    raise KeyError(
        f"Unknown model adapter '{model_name_or_repo}'. Registered: {', '.join(list_adapters())}"
    )


get_model_adapter = get_adapter
