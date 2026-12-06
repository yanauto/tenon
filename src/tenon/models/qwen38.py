from __future__ import annotations

import json
from typing import Any

from tenon.core.interfaces import EncodedPrompt, LoRATargetPlan, ModelSpec, ParsedTurn
from tenon.core.io_utils import sha256_text
from tenon.core.schemas import EffortTier
from tenon.models.parsing import parse_qwen_output

QWEN38_REVISION_SHA = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
QWEN38_FP8_REVISION_SHA = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"

# Verified against Qwen/Qwen3.8-27B safetensors headers (48 Gated DeltaNet + 16 full attn + 64 MLP).
QWEN38_LORA_TARGETS_R1: tuple[str, ...] = (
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
QWEN38_LORA_TARGETS_R2: tuple[str, ...] = (
    *QWEN38_LORA_TARGETS_R1,
    "in_proj_a",
    "in_proj_b",
)


class Qwen38Adapter:
    """ModelAdapter for Qwen/Qwen3.8-27B (qwen3_5 hybrid dense architecture)."""

    def __init__(
        self,
        *,
        repo_id: str = "Qwen/Qwen3.8-27B",
        revision_sha: str | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        is_fp8 = repo_id.endswith("-FP8")
        sha = revision_sha or (QWEN38_FP8_REVISION_SHA if is_fp8 else QWEN38_REVISION_SHA)
        self.spec = ModelSpec(
            name="qwen38-27b-fp8" if is_fp8 else "qwen38-27b",
            repo_id=repo_id,
            revision_sha=sha,
            arch_family="hybrid_dense",
            context_limit=262144,
            adapter_output_name="Qwen3.8-27B-Tenon",
            attn_implementation="sdpa",
            packing_allowed=True,
            trust_remote_code=False,
        )
        self._tokenizer = tokenizer

    def resolve_reasoning_effort(
        self,
        effort_tier: EffortTier,
        *,
        for_vllm_api: bool = False,
    ) -> dict[str, Any]:
        # Qwen3.8 chat_template.jinja only permits ('xhigh', 'medium', 'low'); 'high' raises error.
        if effort_tier == EffortTier.OFF:
            return {"enable_thinking": False}
        tier_map = {
            EffortTier.EXPLORE: "low",
            EffortTier.STANDARD: "medium",
            EffortTier.DEEP: "xhigh",
        }
        return {
            "enable_thinking": True,
            "reasoning_effort": tier_map[effort_tier],
        }

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        effort_tier: EffortTier = EffortTier.STANDARD,
    ) -> EncodedPrompt:
        effort_kwargs = self.resolve_reasoning_effort(effort_tier, for_vllm_api=False)
        if self._tokenizer is not None:
            rendered = self._tokenizer.apply_chat_template(
                messages,
                tools=tools or None,
                add_generation_prompt=True,
                tokenize=False,
                preserve_thinking=True,
                **effort_kwargs,
            )
            token_ids = self._tokenizer.encode(rendered, add_special_tokens=False)
            return EncodedPrompt(
                text=rendered,
                token_ids=list(token_ids),
                effort_kwargs=effort_kwargs,
                prompt_sha256=sha256_text(rendered),
            )

        rendered = self._render_chatml_fallback(messages, tools=tools, effort_kwargs=effort_kwargs)
        return EncodedPrompt(
            text=rendered,
            token_ids=None,
            effort_kwargs=effort_kwargs,
            prompt_sha256=sha256_text(rendered),
        )

    def _render_chatml_fallback(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        effort_kwargs: dict[str, Any],
    ) -> str:
        parts: list[str] = []
        reasoning_effort = effort_kwargs.get("reasoning_effort")
        effort_line = f"Reasoning effort is set to {reasoning_effort}." if reasoning_effort else ""

        sys_body_parts: list[str] = []
        if effort_line:
            sys_body_parts.append(effort_line)
        if tools:
            tools_blob = "\n".join(json.dumps(t, ensure_ascii=False, sort_keys=True) for t in tools)
            sys_body_parts.append(f"# Tools\n\n<tools>\n{tools_blob}\n</tools>")

        start_idx = 0
        if messages and messages[0].get("role") == "system":
            sys_content = str(messages[0].get("content") or "").strip()
            if sys_content:
                sys_body_parts.append(sys_content)
            start_idx = 1
        if sys_body_parts:
            parts.append(f"<|im_start|>system\n{'\n\n'.join(sys_body_parts)}<|im_end|>\n")

        for msg in messages[start_idx:]:
            role = msg.get("role", "user")
            content = str(msg.get("content") or "")
            if role == "tool":
                # Qwen3.8 chat_template.jinja wraps tool results in user role + <tool_response>.
                parts.append(
                    f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
                )
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

        if effort_kwargs.get("enable_thinking", True):
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def parse_output(
        self,
        raw_text: str,
        raw_token_ids: list[int] | None = None,
    ) -> ParsedTurn:
        return parse_qwen_output(raw_text, raw_token_ids=raw_token_ids)

    def map_tool_response_message(
        self,
        call_id: str,
        tool_name: str,
        content: str,
    ) -> dict[str, Any]:
        # Match Qwen3.8 chat_template.jinja tool-response framing under user role.
        return {
            "role": "user",
            "content": f"<tool_response>\n{content}\n</tool_response>",
        }

    def default_lora_targets(self, round_idx: int = 1) -> LoRATargetPlan:
        if round_idx <= 1:
            return LoRATargetPlan(
                r=16,
                alpha=32,
                dropout=0.05,
                target_modules=list(QWEN38_LORA_TARGETS_R1),
                frozen_patterns=["model.visual", "mtp"],
            )
        return LoRATargetPlan(
            r=32,
            alpha=64,
            dropout=0.05,
            target_modules=list(QWEN38_LORA_TARGETS_R2),
            frozen_patterns=["model.visual", "mtp"],
        )

    def training_loader_kwargs(self) -> dict[str, Any]:
        return {
            "causal_lm_class": "Qwen3_5ForCausalLM",
            "attn_implementation": self.spec.attn_implementation,
            "packing": self.spec.packing_allowed,
            "trust_remote_code": self.spec.trust_remote_code,
            "max_download_workers": 8,
            "requires_tiktoken": False,
            "bnb_4bit_supported": True,
            "chunked_ce_loss": True,
            "dataset_num_proc": 2,
            "device_map": {"": 0},
            "min_disk_free_gib": 95,
        }

    def vllm_serve_args(
        self,
        precision: str = "bf16",
        adapter_path: str | None = None,
    ) -> list[str]:
        model_id = "Qwen/Qwen3.8-27B-FP8" if precision.lower() == "fp8" else self.spec.repo_id
        args = [
            "vllm",
            "serve",
            model_id,
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "8",
            "--kv-cache-dtype",
            "fp8",
            "--language-model-only",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
            "--reasoning-parser",
            "qwen3",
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
