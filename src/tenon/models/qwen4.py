from __future__ import annotations

import json
from typing import Any

from tenon.core.interfaces import EncodedPrompt, LoRATargetPlan, ModelSpec, ParsedTurn
from tenon.core.io_utils import sha256_text
from tenon.core.schemas import EffortTier
from tenon.models.parsing import parse_qwen_output

QWEN4_REVISION_SHA = "849378c8db0d4537b7c6731738147378729d8920"
QWEN4_FP8_REVISION_SHA = "4d35041fcd017a5608bd83bb65388757919d029c"
QWEN4_THINK_TOKEN_ID = 248068

# Verified against Qwen/Qwen4-35B-A3B safetensors headers & vLLM Qwen4Exp SupportsLoRA mapping.
# All Round 1 targets stay native BF16 even in Qwen/Qwen4-35B-A3B-FP8.
QWEN4_LORA_TARGETS_R1: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
# Round 2 selectively expands into vLLM-mapped hyper-connections & PLE projections,
# keeping 3D fused routed experts (mlp.experts), router (mlp.gate), and PLE n-gram table frozen.
QWEN4_LORA_TARGETS_R2: tuple[str, ...] = (
    *QWEN4_LORA_TARGETS_R1,
    "input_mix_weight_down",
    "input_mix_weight_up",
    "key_proj",
    "value_proj",
)
QWEN4_FROZEN_PATTERNS: tuple[str, ...] = (
    "mlp.experts.",
    "mlp.gate.",
    "ple.ple_embedding.",
    "model.visual.",
    "mtp.",
)


class Qwen4Adapter:
    """ModelAdapter for Qwen/Qwen4-35B-A3B (qwen4_moe hybrid MoE + PLE + QSA + HC)."""

    def __init__(
        self,
        *,
        repo_id: str = "Qwen/Qwen4-35B-A3B",
        revision_sha: str | None = None,
        tokenizer: Any | None = None,
        # Colab G4 is SM 12.0 (RTX PRO 6000 Blackwell); vLLM QSA NVFP4 is SM 10.0 only.
        kv_cache_dtype: str = "auto",
    ) -> None:
        is_fp8 = repo_id.endswith("-FP8")
        sha = revision_sha or (QWEN4_FP8_REVISION_SHA if is_fp8 else QWEN4_REVISION_SHA)
        self.spec = ModelSpec(
            name="qwen4-35b-a3b-fp8" if is_fp8 else "qwen4-35b-a3b",
            repo_id=repo_id,
            revision_sha=sha,
            arch_family="hybrid_moe_ple",
            context_limit=1048576,
            adapter_output_name="Qwen4-35B-A3B-Tenon",
            # Qwen4MoePreTrainedModel._supports_flash_attn is False in transformers v5.26.0.
            attn_implementation="sdpa",
            # packing=True leaks across documents through QSA sparse attention & PLE n-grams.
            packing_allowed=False,
            # Required for Qwen4's tiktoken-backed encoding_qwen4.py reference tokenizer.
            trust_remote_code=True,
        )
        self._tokenizer = tokenizer
        self._kv_cache_dtype = kv_cache_dtype

    def resolve_reasoning_effort(
        self,
        effort_tier: EffortTier,
        *,
        for_vllm_api: bool = False,
    ) -> dict[str, Any]:
        # Qwen4 encoding_qwen4.py accepts ('xhigh', 'high', 'low', 'off') and raises on 'medium'.
        # vLLM OpenAI API expects 'none' (not 'off') to disable thinking.
        if effort_tier == EffortTier.OFF:
            return {"reasoning_effort": "none" if for_vllm_api else "off"}
        tier_map = {
            EffortTier.EXPLORE: "low",
            EffortTier.STANDARD: "high",
            EffortTier.DEEP: "xhigh",
        }
        return {"reasoning_effort": tier_map[effort_tier]}

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        effort_tier: EffortTier = EffortTier.STANDARD,
    ) -> EncodedPrompt:
        effort_kwargs = self.resolve_reasoning_effort(effort_tier, for_vllm_api=False)
        if self._tokenizer is not None:
            # Must use tokenize=True so Qwen4's tiktoken encoder applies allow_special=False
            # on untrusted user code, preventing literal '<think>' from becoming a control token.
            encoded = self._tokenizer.apply_chat_template(
                messages,
                tools=tools or [],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                preserve_thinking=True,
                **effort_kwargs,
            )
            raw_ids = encoded["input_ids"]
            if hasattr(raw_ids, "tolist"):
                raw_ids = raw_ids.tolist()
            if raw_ids and isinstance(raw_ids[0], list):
                raw_ids = raw_ids[0]
            token_ids = [int(tid) for tid in raw_ids]
            canonical_key = json.dumps(
                {"ids": token_ids, "effort": effort_kwargs}, separators=(",", ":")
            )
            return EncodedPrompt(
                text=None,
                token_ids=token_ids,
                effort_kwargs=effort_kwargs,
                prompt_sha256=sha256_text(canonical_key),
            )

        rendered = self._render_compat_fallback(messages, tools=tools, effort_kwargs=effort_kwargs)
        return EncodedPrompt(
            text=rendered,
            token_ids=None,
            effort_kwargs=effort_kwargs,
            prompt_sha256=sha256_text(rendered),
        )

    def _render_compat_fallback(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        effort_kwargs: dict[str, Any],
    ) -> str:
        effort = effort_kwargs.get("reasoning_effort", "high")
        parts: list[str] = []
        sys_header = f"<|im_start|>system\nReasoning effort is set to {effort}."
        if tools:
            tools_blob = "\n".join(json.dumps(t, ensure_ascii=False, sort_keys=True) for t in tools)
            sys_header += f"\n\n# Tools\n\n<tools>\n{tools_blob}\n</tools>"
        sys_header += "<|im_end|>\n"
        parts.append(sys_header)

        for msg in messages:
            role = "system" if msg.get("role") == "developer" else msg.get("role", "user")
            content = str(msg.get("content") or "")
            if role == "tool":
                parts.append(f"<|im_start|>tool\n{content}\n<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

        if effort == "off":
            parts.append("<|im_start|>assistant\n<think></think>")
        else:
            parts.append("<|im_start|>assistant\n<think>")
        return "".join(parts)

    def parse_output(
        self,
        raw_text: str,
        raw_token_ids: list[int] | None = None,
    ) -> ParsedTurn:
        return parse_qwen_output(
            raw_text,
            raw_token_ids=raw_token_ids,
            think_token_id=QWEN4_THINK_TOKEN_ID,
        )

    def map_tool_response_message(
        self,
        call_id: str,
        tool_name: str,
        content: str,
    ) -> dict[str, Any]:
        # Qwen4 natively handles role="tool" and orders consecutive tool responses by tool_call_id.
        return {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool_name,
            "content": content,
        }

    def default_lora_targets(self, round_idx: int = 1) -> LoRATargetPlan:
        if round_idx <= 1:
            return LoRATargetPlan(
                r=16,
                alpha=32,
                dropout=0.05,
                target_modules=list(QWEN4_LORA_TARGETS_R1),
                frozen_patterns=list(QWEN4_FROZEN_PATTERNS),
            )
        return LoRATargetPlan(
            r=32,
            alpha=64,
            dropout=0.05,
            target_modules=list(QWEN4_LORA_TARGETS_R2),
            frozen_patterns=list(QWEN4_FROZEN_PATTERNS),
        )

    def training_loader_kwargs(self) -> dict[str, Any]:
        is_fp8 = self.spec.repo_id.endswith("-FP8")
        return {
            "causal_lm_class": "Qwen4MoeForCausalLM",
            "attn_implementation": "sdpa",
            "packing": False,
            "trust_remote_code": True,
            # Cap concurrent shard downloads on 113.7 GB BF16 to limit transient .incomplete disk.
            "max_download_workers": 8 if is_fp8 else 4,
            "requires_tiktoken": True,
            # Vanilla bitsandbytes 4-bit skips fused 3D nn.Parameter MoE experts (60 GiB BF16).
            "bnb_4bit_supported": False,
            "chunked_ce_loss": True,
            # Single-worker dataloader avoids fork multiplying host RAM alongside 38.2 GiB PLE.
            "dataset_num_proc": 1,
            "ple_cpu_offload_params": ["ple.ple_embedding.ngram_embedding.weight"],
            # Use device_map="auto" + generous GPU max_memory (~94% VRAM) so transformers honors
            # _no_placement_params (keeping 38.15 GiB PLE natively on CPU without accelerate hooks)
            # while placing 100% of the 65.27 GiB backbone on cuda:0 with zero meta offload.
            "device_map": "auto",
            "gpu_max_memory_fraction": 0.94,
            "cpu_max_memory_gib": 150,
            "min_disk_free_gib": 95 if is_fp8 else 150,
        }

    def vllm_serve_args(
        self,
        precision: str = "fp8",
        adapter_path: str | None = None,
    ) -> list[str]:
        model_id = "Qwen/Qwen4-35B-A3B-FP8" if precision.lower() == "fp8" else "Qwen/Qwen4-35B-A3B"
        args = [
            "vllm",
            "serve",
            model_id,
            "--trust-remote-code",
            "--language-model-only",
            "--enable-prefix-caching",
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "8",
            "--disable-flashinfer-autotune",
            "--kv-cache-dtype",
            self._kv_cache_dtype,
            "--attention-config.indexer_kv_dtype",
            "fp8",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen4",
            "--reasoning-parser",
            "qwen4",
        ]
        if adapter_path:
            args.extend(
                [
                    "--enable-lora",
                    "--max-lora-rank",
                    "32",
                    "--max-loras",
                    "2",
                    "--lora-modules",
                    f"tenon_lora={adapter_path}",
                ]
            )
        return args
