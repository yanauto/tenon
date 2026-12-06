from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.schemas import (
    AuditAgentTask,
    AuditAgentTrajectory,
    DecodeParams,
    EffortTier,
    EvalArm,
    HarnessTelemetry,
    ToolCallRecord,
    TrackName,
    VerifierResult,
)


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    revision_sha: str = Field(min_length=1)
    arch_family: Literal["hybrid_dense", "hybrid_moe_ple", "generic"]
    context_limit: int = Field(ge=1024)
    adapter_output_name: str = Field(min_length=1)
    attn_implementation: Literal["sdpa", "flash_attention_2", "eager"] = "sdpa"
    packing_allowed: bool = True
    trust_remote_code: bool = False


class LoRATargetPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    r: int = Field(ge=1)
    alpha: int = Field(ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(min_length=1)
    frozen_patterns: list[str] = Field(default_factory=list)


class EncodedPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    token_ids: list[int] | None = None
    effort_kwargs: dict[str, Any] = Field(default_factory=dict)
    prompt_sha256: str = Field(min_length=1)


class ParsedTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    think_text: str = ""
    think_tokens: int = Field(default=0, ge=0)
    think_closed: bool = True
    content: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class GenerationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str
    raw_token_ids: list[int] | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    finish_reason: str = "stop"
    latency_ms: float = Field(default=0.0, ge=0.0)


@runtime_checkable
class ModelAdapter(Protocol):
    spec: ModelSpec

    def resolve_reasoning_effort(
        self,
        effort_tier: EffortTier,
        *,
        for_vllm_api: bool = False,
    ) -> dict[str, Any]: ...

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        effort_tier: EffortTier = EffortTier.STANDARD,
    ) -> EncodedPrompt: ...

    def parse_output(
        self,
        raw_text: str,
        raw_token_ids: list[int] | None = None,
    ) -> ParsedTurn: ...

    def map_tool_response_message(
        self,
        call_id: str,
        tool_name: str,
        content: str,
    ) -> dict[str, Any]: ...

    def default_lora_targets(self, round_idx: int = 1) -> LoRATargetPlan: ...

    def training_loader_kwargs(self) -> dict[str, Any]: ...

    def vllm_serve_args(
        self,
        precision: str = "bf16",
        adapter_path: str | None = None,
    ) -> list[str]: ...


@runtime_checkable
class InferenceBackend(Protocol):
    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        decode: DecodeParams,
        tools: list[dict[str, Any]] | None = None,
        adapter_name: str | None = None,
    ) -> GenerationResponse: ...


@runtime_checkable
class DeterministicVerifier(Protocol):
    track: TrackName

    def verify(self, sample: Any, prediction: Any) -> VerifierResult: ...


ToolExecutor = Callable[[str, dict[str, Any]], dict[str, Any]]


@runtime_checkable
class DefensiveHarness(Protocol):
    arm: EvalArm

    def build_messages(
        self,
        system_instructions: str,
        untrusted_blocks: dict[str, str],
        task_instructions: str,
    ) -> list[dict[str, Any]]: ...

    def run_single_turn(
        self,
        backend: InferenceBackend,
        adapter: ModelAdapter,
        messages: list[dict[str, Any]],
        *,
        decode: DecodeParams,
    ) -> tuple[ParsedTurn, HarnessTelemetry, GenerationResponse]: ...

    def run_agent_loop(
        self,
        backend: InferenceBackend,
        adapter: ModelAdapter,
        task: AuditAgentTask,
        tool_executor: ToolExecutor,
        *,
        decode: DecodeParams,
    ) -> tuple[AuditAgentTrajectory, HarnessTelemetry]: ...
