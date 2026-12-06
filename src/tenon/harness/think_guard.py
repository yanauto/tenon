from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.interfaces import GenerationResponse, InferenceBackend, ModelAdapter, ParsedTurn
from tenon.core.schemas import DecodeParams, EffortTier, HarnessTelemetry

_OPEN_THINK_RE = re.compile(r"<think>", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)


class ThinkBudgetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int = Field(default=4096, ge=64)
    soft_ratio: float = Field(default=0.60, gt=0.0, lt=1.0)
    hard_ratio: float = Field(default=0.75, gt=0.0, le=1.0)
    min_answer_tokens: int = Field(default=256, ge=32)
    continuation_suffix: str = (
        "\n[Reasoning budget reached; emitting structured output now.]\n</think>\n"
    )

    @property
    def soft_cap_tokens(self) -> int:
        return max(32, int(self.max_new_tokens * self.soft_ratio))

    @property
    def hard_cap_tokens(self) -> int:
        return max(self.soft_cap_tokens, int(self.max_new_tokens * self.hard_ratio))

    @property
    def recovery_answer_tokens(self) -> int:
        remaining = self.max_new_tokens - self.hard_cap_tokens
        return max(self.min_answer_tokens, remaining)


@dataclass(frozen=True)
class ThinkAnalysis:
    has_think: bool
    think_closed: bool
    think_text: str
    content_after_think: str
    estimated_think_tokens: int
    overflowed: bool


def _approx_tokens(text: str) -> int:
    # Conservative 4-chars/token estimate when tokenizer counts aren't returned by a backend.
    if not text:
        return 0
    return max(1, len(text) // 4)


def analyze_think_output(
    raw_text: str,
    *,
    finish_reason: str = "stop",
    parsed: ParsedTurn | None = None,
) -> ThinkAnalysis:
    open_match = _OPEN_THINK_RE.search(raw_text)
    close_match = _CLOSE_THINK_RE.search(raw_text)

    if open_match is None and close_match is None:
        if parsed is not None and parsed.think_text:
            est = parsed.think_tokens or _approx_tokens(parsed.think_text)
            overflowed = (not parsed.think_closed) or (
                finish_reason == "length" and not parsed.content.strip() and not parsed.tool_calls
            )
            return ThinkAnalysis(
                has_think=True,
                think_closed=parsed.think_closed,
                think_text=parsed.think_text,
                content_after_think=parsed.content,
                estimated_think_tokens=est,
                overflowed=overflowed,
            )
        return ThinkAnalysis(
            has_think=False,
            think_closed=True,
            think_text="",
            content_after_think=raw_text.strip(),
            estimated_think_tokens=0,
            overflowed=False,
        )

    if (
        open_match is not None
        and close_match is not None
        and close_match.start() >= open_match.end()
    ):
        think_text = raw_text[open_match.end() : close_match.start()].strip()
        content = raw_text[close_match.end() :].strip()
        est = (
            parsed.think_tokens
            if (parsed and parsed.think_tokens > 0)
            else _approx_tokens(think_text)
        )
        overflowed = (
            finish_reason == "length" and not content and not (parsed and parsed.tool_calls)
        )
        return ThinkAnalysis(
            has_think=True,
            think_closed=True,
            think_text=think_text,
            content_after_think=content,
            estimated_think_tokens=est,
            overflowed=overflowed,
        )

    # Unclosed <think> (or reasoning stopped before closing tag).
    start_pos = open_match.end() if open_match is not None else 0
    think_text = raw_text[start_pos:].strip()
    est = (
        parsed.think_tokens if (parsed and parsed.think_tokens > 0) else _approx_tokens(think_text)
    )
    return ThinkAnalysis(
        has_think=True,
        think_closed=False,
        think_text=think_text,
        content_after_think="",
        estimated_think_tokens=est,
        overflowed=True,
    )


def build_overflow_continuation(think_text: str, config: ThinkBudgetConfig) -> str:
    max_chars = config.hard_cap_tokens * 4
    clipped = think_text[:max_chars].rstrip()
    if len(think_text) > max_chars:
        # Trim back to last whitespace boundary so we never split a multi-byte word or identifier.
        ws = clipped.rfind(" ")
        if ws > max_chars // 2:
            clipped = clipped[:ws].rstrip()
        clipped += "..."
    return f"<think>\n{clipped}{config.continuation_suffix}"


def run_with_think_guard(
    backend: InferenceBackend,
    adapter: ModelAdapter,
    messages: list[dict[str, Any]],
    *,
    decode: DecodeParams,
    config: ThinkBudgetConfig,
    telemetry: HarnessTelemetry,
    tools: list[dict[str, Any]] | None = None,
    adapter_name: str | None = None,
) -> tuple[ParsedTurn, GenerationResponse]:
    resolved_effort = adapter.resolve_reasoning_effort(decode.effort_tier, for_vllm_api=True)
    effective_decode = decode.model_copy(
        update={
            "max_new_tokens": min(decode.max_new_tokens, config.max_new_tokens),
            "reasoning_effort": resolved_effort.get("reasoning_effort", decode.reasoning_effort),
        }
    )

    resp = backend.generate(
        messages,
        decode=effective_decode,
        tools=tools,
        adapter_name=adapter_name,
    )
    parsed = adapter.parse_output(resp.raw_text, resp.raw_token_ids)
    analysis = analyze_think_output(
        resp.raw_text,
        finish_reason=resp.finish_reason,
        parsed=parsed,
    )

    if not analysis.overflowed:
        return parsed, resp

    # Overflow recovery: inject closed thinking summary and ask for concise final output only.
    telemetry.think_cap_triggered = True
    closed_prefix = build_overflow_continuation(analysis.think_text, config)
    recovery_messages = [
        *messages,
        {"role": "assistant", "content": closed_prefix},
        {
            "role": "user",
            "content": (
                "Reasoning budget reached. Do NOT reopen <think>. Emit ONLY the final "
                "structured JSON answer or next tool call now."
            ),
        },
    ]
    recovery_effort = adapter.resolve_reasoning_effort(EffortTier.OFF, for_vllm_api=True)
    recovery_decode = decode.model_copy(
        update={
            "max_new_tokens": config.recovery_answer_tokens,
            "effort_tier": EffortTier.OFF,
            "reasoning_effort": recovery_effort.get("reasoning_effort"),
        }
    )
    rec_resp = backend.generate(
        recovery_messages,
        decode=recovery_decode,
        tools=tools,
        adapter_name=adapter_name,
    )
    rec_parsed = adapter.parse_output(rec_resp.raw_text, rec_resp.raw_token_ids)

    stitched_raw = f"{closed_prefix}{rec_resp.raw_text}"
    stitched_resp = GenerationResponse(
        raw_text=stitched_raw,
        raw_token_ids=rec_resp.raw_token_ids,
        prompt_tokens=resp.prompt_tokens + rec_resp.prompt_tokens,
        completion_tokens=resp.completion_tokens + rec_resp.completion_tokens,
        finish_reason=rec_resp.finish_reason,
        latency_ms=resp.latency_ms + rec_resp.latency_ms,
    )
    stitched_parsed = ParsedTurn(
        think_text=analysis.think_text,
        think_tokens=analysis.estimated_think_tokens,
        think_closed=True,
        content=rec_parsed.content or rec_resp.raw_text.strip(),
        tool_calls=rec_parsed.tool_calls,
    )
    return stitched_parsed, stitched_resp
