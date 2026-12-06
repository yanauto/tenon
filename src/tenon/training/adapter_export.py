from __future__ import annotations

import json
import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tenon.colab.hf_sync import assert_sanitized_bundle
from tenon.core.interfaces import ModelAdapter
from tenon.core.io_utils import atomic_write_json, atomic_write_text, sha256_file
from tenon.core.schemas import RunManifest
from tenon.core.time_utils import now_cst_iso

# Leaf module names verified in vLLM SupportsLoRA packed_modules_mapping (main branch).
VLLM_SUPPORTED_LORA_LEAVES: dict[str, frozenset[str]] = {
    "hybrid_dense": frozenset(
        {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        }
    ),
    "hybrid_moe_ple": frozenset(
        {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "key_proj",
            "value_proj",
            "input_mix_weight_down",
            "input_mix_weight_up",
            "block_inject_weight",
        }
    ),
}

FORBIDDEN_ADAPTER_PATTERNS: tuple[str, ...] = (
    "mlp.experts.",
    # Trailing dot ensures MoE router (`mlp.gate.weight`) never matches dense `mlp.gate_proj`.
    "mlp.gate.",
    "ple.ple_embedding.",
    "ngram_embedding",
    "model.visual.",
    "visual.blocks.",
    "mtp.",
)


class ParityAuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    key_count: int
    detected_prefix: str
    vllm_compatible_prefix: bool
    adapted_leaf_modules: list[str] = Field(default_factory=list)
    forbidden_hits: list[str] = Field(default_factory=list)
    unsupported_vllm_leaves: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _extract_leaf_module(tensor_key: str) -> str:
    # Strip trailing ".lora_A.weight" / ".lora_B.default.weight" etc.
    parts = tensor_key.split(".")
    for idx, part in enumerate(parts):
        if part.startswith("lora_"):
            return parts[idx - 1] if idx > 0 else part
    return parts[-2] if len(parts) >= 2 else parts[-1]


def audit_adapter_vllm_parity(
    adapter_keys: list[str],
    arch_family: str,
) -> ParityAuditResult:
    """Audit PEFT safetensors keys for frozen-module leaks and vLLM --enable-lora compatibility."""
    forbidden_hits: list[str] = []
    leaves: set[str] = set()
    prefixes: set[str] = set()

    for key in adapter_keys:
        for pat in FORBIDDEN_ADAPTER_PATTERNS:
            if pat in key:
                forbidden_hits.append(f"{key} (matched {pat})")
        leaves.add(_extract_leaf_module(key))
        if ".model.language_model.layers." in key:
            prefixes.add("base_model.model.model.language_model.layers.")
        elif ".model.layers." in key:
            prefixes.add("base_model.model.model.layers.")
        elif ".layers." in key:
            prefixes.add("layers.")

    supported_leaves = VLLM_SUPPORTED_LORA_LEAVES.get(arch_family, frozenset())
    unsupported = sorted(leaves - supported_leaves) if supported_leaves else []
    detected_prefix = ", ".join(sorted(prefixes)) if prefixes else "unknown"

    # Both CausalLM (`model.layers.`) and ConditionalGeneration (`model.language_model.layers.`)
    # are recognized by vLLM's WeightsMapper / Qwen3_5 & Qwen4Exp LoRA loader, but must be uniform.
    vllm_prefix_ok = len(prefixes) == 1 and next(iter(prefixes)) in {
        "base_model.model.model.layers.",
        "base_model.model.model.language_model.layers.",
    }
    notes: list[str] = []
    if len(prefixes) > 1:
        notes.append(f"Mixed adapter key prefixes detected: {sorted(prefixes)}")
    if not adapter_keys:
        notes.append("Adapter contains zero tensor keys")

    passed = bool(adapter_keys) and not forbidden_hits and not unsupported and vllm_prefix_ok
    return ParityAuditResult(
        passed=passed,
        key_count=len(adapter_keys),
        detected_prefix=detected_prefix,
        vllm_compatible_prefix=vllm_prefix_ok,
        adapted_leaf_modules=sorted(leaves),
        forbidden_hits=forbidden_hits,
        unsupported_vllm_leaves=unsupported,
        notes=notes,
    )


def _render_apply_adapter_script(adapter: ModelAdapter) -> str:
    loader = adapter.training_loader_kwargs()
    causal_cls = loader["causal_lm_class"]
    attn_impl = loader["attn_implementation"]
    trust_rc = "True" if adapter.spec.trust_remote_code else "False"
    device_map_repr = repr(loader.get("device_map", {"": 0}))
    return f'''#!/usr/bin/env python3
"""Standalone reproducible loader for {adapter.spec.adapter_output_name} defensive LoRA adapter.

Preserves 100% of base model weights & safety guardrails; applies lightweight LoRA adapter
directly on top of the official Hugging Face base checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="{adapter.spec.repo_id}")
    ap.add_argument("--revision", default="{adapter.spec.revision_sha}")
    ap.add_argument("--adapter-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    if "{causal_cls}" == "Qwen4MoeForCausalLM":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeForCausalLM as ModelCls,
        )
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5ForCausalLM as ModelCls,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        revision=args.revision,
        trust_remote_code={trust_rc},
    )
    base = ModelCls.from_pretrained(
        args.base_model,
        revision=args.revision,
        torch_dtype=torch.bfloat16,
        attn_implementation="{attn_impl}",
        device_map={device_map_repr},
        trust_remote_code={trust_rc},
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()
    print(
        f"Loaded {{args.base_model}} + adapter from {{args.adapter_dir}} "
        f"(tokenizer={{type(tokenizer).__name__}})"
    )
    if args.verify_only:
        print("Verification complete.")


if __name__ == "__main__":
    main()
'''


def _read_safetensors_keys(safetensors_path: Path) -> list[str]:
    import struct

    with safetensors_path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
    return [k for k in header if k != "__metadata__"]


def export_adapter_bundle(
    adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    adapter: ModelAdapter,
    run_manifest: RunManifest,
    sanitize_check: bool = True,
) -> tuple[Path, ParityAuditResult]:
    """Export auditable LoRA bundle with SHA256SUMS.txt, tenon_manifest.json & apply_adapter.py."""
    src = Path(adapter_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    weights_src = src / "adapter_model.safetensors"
    config_src = src / "adapter_config.json"
    if not weights_src.is_file() or not config_src.is_file():
        raise FileNotFoundError(
            f"Expected adapter_model.safetensors and adapter_config.json inside {src}"
        )

    keys = _read_safetensors_keys(weights_src)
    parity = audit_adapter_vllm_parity(keys, adapter.spec.arch_family)
    if not parity.passed:
        raise ValueError(
            f"Adapter parity audit failed: forbidden={parity.forbidden_hits}, "
            f"unsupported={parity.unsupported_vllm_leaves}, prefix={parity.detected_prefix}, "
            f"notes={parity.notes}"
        )

    shutil.copy2(weights_src, dst / "adapter_model.safetensors")
    shutil.copy2(config_src, dst / "adapter_config.json")
    atomic_write_text(dst / "apply_adapter.py", _render_apply_adapter_script(adapter))

    manifest_data = run_manifest.model_dump(mode="json")
    manifest_data["adapter_sha256"] = sha256_file(dst / "adapter_model.safetensors")
    manifest_data["exported_at_cst"] = now_cst_iso()
    manifest_data["parity_audit"] = parity.model_dump(mode="json")
    atomic_write_json(dst / "tenon_manifest.json", manifest_data)

    # Compute deterministic SHA256SUMS.txt using relative filenames only (zero host paths).
    tracked_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "apply_adapter.py",
        "tenon_manifest.json",
    ]
    checksum_lines = [f"{sha256_file(dst / name)}  {name}" for name in tracked_files]
    atomic_write_text(dst / "SHA256SUMS.txt", "\n".join(checksum_lines) + "\n")

    if sanitize_check:
        assert_sanitized_bundle(dst)
    return dst, parity
