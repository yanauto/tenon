from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from tenon.core.interfaces import (
    GenerationResponse,
    InferenceBackend,
    ModelAdapter,
    ParsedTurn,
    ToolExecutor,
)
from tenon.core.schemas import (
    AuditAgentStep,
    AuditAgentTask,
    AuditAgentTrajectory,
    DecodeParams,
    EffortTier,
    EvalArm,
    HarnessTelemetry,
)
from tenon.harness.context_compactor import ContextCompactor, WorkingStateBoard
from tenon.harness.json_repair import extract_and_repair_json, validate_json_model
from tenon.harness.loop_breaker import LoopBreaker, is_submission_tool
from tenon.harness.prompt_builder import PromptBuilder, wrap_untrusted_block
from tenon.harness.static_checks import extract_input_files_from_messages, run_static_self_check
from tenon.harness.think_guard import ThinkBudgetConfig, run_with_think_guard
from tenon.harness.tool_compressor import (
    BM25ToolRetriever,
    DefensiveCodeModeSandbox,
    tool_spec_to_openai_schema,
)


class HarnessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    harness_version: Literal["v2", "v3"] = "v3"
    tool_mode: Literal["retrieval", "codemode"] = "retrieval"
    max_core_tools: int = Field(default=12, ge=1, le=16)
    max_active_tools: int = Field(default=18, ge=4, le=24)
    loop_window: int = Field(default=6, ge=2)
    max_exact_repeats: int = Field(default=2, ge=2)
    max_loop_interventions: int = Field(default=3, ge=1)
    keep_recent_turns: int = Field(default=2, ge=1)
    max_stale_tool_chars: int = Field(default=800, ge=128)
    compaction_char_threshold: int = Field(default=24_000, ge=2048)
    enable_json_repair: bool = True
    max_schema_retries: int = Field(default=1, ge=0, le=2)
    max_static_check_retries: int = Field(default=1, ge=0, le=2)
    enable_think_guard: bool = True
    think_budget: ThinkBudgetConfig = Field(default_factory=ThinkBudgetConfig)


def _format_tool_output(raw_output: dict[str, Any], *, isolate: bool) -> tuple[str, int]:
    serialized = json.dumps(raw_output, ensure_ascii=False, sort_keys=True)
    if not isolate:
        return serialized, 0
    return wrap_untrusted_block("tool_output", serialized)


class RawHarness:
    """Zero-intervention control harness for Arm 1 (Base Raw) and Arm 3 (LoRA Raw)."""

    def __init__(self, arm: Literal[EvalArm.BASE_RAW, EvalArm.LORA_RAW] = EvalArm.BASE_RAW) -> None:
        self.arm: EvalArm = arm

    def build_messages(
        self,
        system_instructions: str,
        untrusted_blocks: dict[str, str],
        task_instructions: str,
    ) -> list[dict[str, Any]]:
        parts = [task_instructions.strip()]
        for key, value in untrusted_blocks.items():
            parts.append(f"### {key}\n{value}")
        return [
            {"role": "system", "content": system_instructions.strip()},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    def run_single_turn(
        self,
        backend: InferenceBackend,
        adapter: ModelAdapter,
        messages: list[dict[str, Any]],
        *,
        decode: DecodeParams,
        adapter_name: str | None = None,
    ) -> tuple[ParsedTurn, HarnessTelemetry, GenerationResponse]:
        effort = adapter.resolve_reasoning_effort(decode.effort_tier, for_vllm_api=True)
        effective_decode = decode.model_copy(
            update={"reasoning_effort": effort.get("reasoning_effort", decode.reasoning_effort)}
        )
        resp = backend.generate(messages, decode=effective_decode, adapter_name=adapter_name)
        parsed = adapter.parse_output(resp.raw_text, resp.raw_token_ids)
        return parsed, HarnessTelemetry(), resp

    def run_agent_loop(
        self,
        backend: InferenceBackend,
        adapter: ModelAdapter,
        task: AuditAgentTask,
        tool_executor: ToolExecutor,
        *,
        decode: DecodeParams,
        adapter_name: str | None = None,
    ) -> tuple[AuditAgentTrajectory, HarnessTelemetry]:
        all_tools = [tool_spec_to_openai_schema(t) for t in task.available_tools]
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a defensive AppSec audit agent. Use the provided tools to inspect "
                    "the workspace and submit a final JSON verdict."
                ),
            },
            {"role": "user", "content": task.prompt},
        ]
        telemetry = HarnessTelemetry()
        steps: list[AuditAgentStep] = []
        files_read: list[str] = []
        final_output: dict[str, Any] | None = None
        completed = False
        terminated_reason: Literal["submitted", "max_turns", "loop_forced_finalize", "error"] = (
            "max_turns"
        )

        effort = adapter.resolve_reasoning_effort(decode.effort_tier, for_vllm_api=True)
        effective_decode = decode.model_copy(
            update={"reasoning_effort": effort.get("reasoning_effort", decode.reasoning_effort)}
        )

        for turn_idx in range(task.max_turns):
            resp = backend.generate(
                messages,
                decode=effective_decode,
                tools=all_tools,
                adapter_name=adapter_name,
            )
            parsed = adapter.parse_output(resp.raw_text, resp.raw_token_ids)
            step = AuditAgentStep(
                turn_idx=turn_idx,
                think_text=parsed.think_text,
                think_tokens=parsed.think_tokens,
                think_closed=parsed.think_closed,
                tool_calls=parsed.tool_calls,
                assistant_text=parsed.content,
                latency_ms=resp.latency_ms,
            )
            messages.append({"role": "assistant", "content": resp.raw_text})

            if not parsed.tool_calls:
                repaired = extract_and_repair_json(parsed.content)
                if isinstance(repaired.data, dict):
                    final_output = repaired.data
                    completed = True
                    terminated_reason = "submitted"
                steps.append(step)
                break

            for call in parsed.tool_calls:
                telemetry.tool_calls += 1
                if is_submission_tool(call.name):
                    final_output = dict(call.arguments)
                    completed = True
                    terminated_reason = "submitted"
                    step.tool_outputs.append({"status": "submitted"})
                    break
                output = tool_executor(call.name, call.arguments)
                step.tool_outputs.append(output)
                path = call.arguments.get("path") or call.arguments.get("file")
                if isinstance(path, str) and path not in files_read:
                    files_read.append(path)
                payload, _ = _format_tool_output(output, isolate=False)
                messages.append(adapter.map_tool_response_message(call.call_id, call.name, payload))

            steps.append(step)
            if completed:
                break

        trajectory = AuditAgentTrajectory(
            sample_id=task.sample_id,
            steps=steps,
            final_output=final_output,
            files_read=files_read,
            completed=completed,
            terminated_reason=terminated_reason,
        )
        return trajectory, telemetry


class TenonDefensiveHarness:
    """Full purely defensive runtime harness for Arm 2 (Base+Harness) and Arm 4 (LoRA+Harness)."""

    def __init__(
        self,
        arm: Literal[EvalArm.BASE_HARNESS, EvalArm.LORA_HARNESS] = EvalArm.BASE_HARNESS,
        config: HarnessConfig | None = None,
    ) -> None:
        self.arm: EvalArm = arm
        self.config = config or HarnessConfig()
        self.prompt_builder = PromptBuilder(include_isolation_preamble=True)
        # Per-thread storage prevents race conditions when EvalRunner shares one harness instance.
        self._tls = threading.local()

    def build_messages(
        self,
        system_instructions: str,
        untrusted_blocks: dict[str, str],
        task_instructions: str,
    ) -> list[dict[str, Any]]:
        messages, neutralized = self.prompt_builder.build_messages(
            system_instructions,
            untrusted_blocks,
            task_instructions,
        )
        self._tls.injection_blocks = neutralized
        return messages

    def run_single_turn(
        self,
        backend: InferenceBackend,
        adapter: ModelAdapter,
        messages: list[dict[str, Any]],
        *,
        decode: DecodeParams,
        response_model: type[BaseModel] | None = None,
        adapter_name: str | None = None,
        input_files: dict[str, str] | None = None,
    ) -> tuple[ParsedTurn, HarnessTelemetry, GenerationResponse]:
        injected = int(getattr(self._tls, "injection_blocks", 0))
        self._tls.injection_blocks = 0
        telemetry = HarnessTelemetry(injection_blocks=injected)

        if self.config.enable_think_guard:
            parsed, resp = run_with_think_guard(
                backend,
                adapter,
                messages,
                decode=decode,
                config=self.config.think_budget,
                telemetry=telemetry,
                adapter_name=adapter_name,
            )
        else:
            effort = adapter.resolve_reasoning_effort(decode.effort_tier, for_vllm_api=True)
            eff_decode = decode.model_copy(
                update={"reasoning_effort": effort.get("reasoning_effort", decode.reasoning_effort)}
            )
            resp = backend.generate(messages, decode=eff_decode, adapter_name=adapter_name)
            parsed = adapter.parse_output(resp.raw_text, resp.raw_token_ids)

        if not self.config.enable_json_repair:
            return parsed, telemetry, resp

        if response_model is not None:
            model_obj, repaired, err = validate_json_model(parsed.content, response_model)
            if repaired and model_obj is not None:
                telemetry.schema_repairs += 1
                parsed = parsed.model_copy(update={"content": model_obj.model_dump_json()})
            elif model_obj is None:
                # Controlled syntax/schema retry without fabricating missing semantic fields.
                for _ in range(self.config.max_schema_retries):
                    retry_msgs = [
                        *messages,
                        {"role": "assistant", "content": resp.raw_text},
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed strict JSON schema validation:\n"
                                f"{err}\n"
                                "Emit ONLY the corrected valid JSON object with no extra text."
                            ),
                        },
                    ]
                    retry_decode = decode.model_copy(update={"effort_tier": EffortTier.EXPLORE})
                    retry_parsed, retry_resp = run_with_think_guard(
                        backend,
                        adapter,
                        retry_msgs,
                        decode=retry_decode,
                        config=self.config.think_budget,
                        telemetry=telemetry,
                        adapter_name=adapter_name,
                    )
                    model_obj, repaired, err = validate_json_model(
                        retry_parsed.content, response_model
                    )
                    if model_obj is not None:
                        telemetry.schema_repairs += 1
                        parsed = retry_parsed.model_copy(
                            update={"content": model_obj.model_dump_json()}
                        )
                        resp = retry_resp
                        break

            # Harness v3 zero-oracle-peeking static self-checks (semgrep --validate, patch apply +
            # language syntax check, and prompt-snapshot span/symbol grounding retry).
            if (
                model_obj is not None
                and self.config.harness_version == "v3"
                and self.config.max_static_check_retries > 0
            ):
                resolved_files = (
                    input_files
                    if input_files is not None
                    else extract_input_files_from_messages(messages)
                )
                for _ in range(self.config.max_static_check_retries):
                    static_res = run_static_self_check(model_obj, input_files=resolved_files)
                    if static_res.passed or not static_res.feedback_prompt:
                        break
                    # Pass compact validated JSON (not full raw_text with <think>) to keep retry
                    # context bounded even on long-context files.
                    retry_msgs = [
                        *messages,
                        {"role": "assistant", "content": model_obj.model_dump_json()},
                        {"role": "user", "content": static_res.feedback_prompt},
                    ]
                    retry_decode = decode.model_copy(update={"effort_tier": EffortTier.EXPLORE})
                    retry_parsed, retry_resp = run_with_think_guard(
                        backend,
                        adapter,
                        retry_msgs,
                        decode=retry_decode,
                        config=self.config.think_budget,
                        telemetry=telemetry,
                        adapter_name=adapter_name,
                    )
                    cand_obj, _rep, _err = validate_json_model(retry_parsed.content, response_model)
                    if cand_obj is None:
                        break
                    cand_check = run_static_self_check(cand_obj, input_files=resolved_files)
                    if cand_check.passed or len(cand_check.errors) < len(static_res.errors):
                        telemetry.schema_repairs += 1
                        model_obj = cand_obj
                        parsed = retry_parsed.model_copy(
                            update={"content": cand_obj.model_dump_json()}
                        )
                        resp = retry_resp
                    if cand_check.passed:
                        break
        else:
            repair_res = extract_and_repair_json(parsed.content)
            if repair_res.repaired and repair_res.data is not None:
                telemetry.schema_repairs += 1
                parsed = parsed.model_copy(
                    update={"content": json.dumps(repair_res.data, ensure_ascii=False)}
                )

        return parsed, telemetry, resp

    def run_agent_loop(
        self,
        backend: InferenceBackend,
        adapter: ModelAdapter,
        task: AuditAgentTask,
        tool_executor: ToolExecutor,
        *,
        decode: DecodeParams,
        adapter_name: str | None = None,
    ) -> tuple[AuditAgentTrajectory, HarnessTelemetry]:
        telemetry = HarnessTelemetry()
        loop_breaker = LoopBreaker(
            window_size=self.config.loop_window,
            max_exact_repeats=self.config.max_exact_repeats,
            max_interventions=self.config.max_loop_interventions,
        )
        compactor = ContextCompactor(
            keep_recent_turns=self.config.keep_recent_turns,
            max_stale_tool_chars=self.config.max_stale_tool_chars,
            compaction_char_threshold=self.config.compaction_char_threshold,
        )
        board = WorkingStateBoard()

        if self.config.tool_mode == "codemode":
            sandbox = DefensiveCodeModeSandbox(task.available_tools)
            active_tools = sandbox.active_openai_tools()
            catalog_note = (
                "Code-Mode active: use search_api and run_audit_script (read-only Python SDK, "
                "zero shell/imports) to gather evidence, then emit final JSON verdict."
            )
            retriever: BM25ToolRetriever | None = None
            submit_tool_names = sorted(
                t.name for t in task.available_tools if is_submission_tool(t.name)
            )
            submit_tools = [
                tool_spec_to_openai_schema(t)
                for t in task.available_tools
                if is_submission_tool(t.name)
            ]
        else:
            retriever = BM25ToolRetriever(
                task.available_tools,
                max_core_tools=self.config.max_core_tools,
                max_active_tools=self.config.max_active_tools,
            )
            sandbox = None
            active_tools = retriever.active_openai_tools()
            catalog_note = retriever.render_category_index()
            submit_tool_names = retriever.submission_tool_names()
            submit_tools = retriever.submission_openai_tools()

        submit_hint = (
            f"submit your verdict using one of: {', '.join(submit_tool_names)}."
            if submit_tool_names
            else "output your final JSON verdict."
        )
        sys_prompt = self.prompt_builder.system_prompt_for_track(task.track) + "\n\n" + catalog_note
        # Keep the trusted task objective in <task_instructions>; workspace files returned by tools
        # carry the untrusted code/decoys and are XML-isolated in <untrusted_tool_output>.
        messages, neutralized = self.prompt_builder.build_messages(
            system_instructions=sys_prompt,
            untrusted_blocks={},
            task_instructions=(
                f"{task.prompt.strip()}\n\n"
                "Inspect the workspace with defensive read-only tools, verify evidence before "
                f"deciding, and {submit_hint}"
            ),
        )
        telemetry.injection_blocks += neutralized

        steps: list[AuditAgentStep] = []
        files_read: list[str] = []
        final_output: dict[str, Any] | None = None
        completed = False
        force_finalize = False
        zero_read_submit_nudges = 0
        terminated_reason: Literal["submitted", "max_turns", "loop_forced_finalize", "error"] = (
            "max_turns"
        )

        for turn_idx in range(task.max_turns):
            messages, cleared_n = compactor.clear_stale_tool_results(messages)
            telemetry.tool_results_cleared += cleared_n
            messages, did_compact = compactor.compact_if_needed(messages, board)
            if did_compact:
                telemetry.compactions_triggered += 1

            if retriever is not None:
                active_tools = retriever.active_openai_tools()

            is_final_turn = turn_idx == task.max_turns - 1
            finalizing_this_turn = force_finalize
            if is_final_turn and not finalizing_this_turn and turn_idx > 0:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[HARNESS_FINAL_TURN] This is your final turn. Do not run more "
                            f"exploratory calls; {submit_hint}"
                        ),
                    }
                )

            # Under Harness v3, reserve EXPLORE effort strictly for initial turn-0 workspace
            # discovery; once inspecting code or submitting a verdict, restore full
            # decode.effort_tier so reasoning never downgrades below Raw inference.
            if self.config.harness_version == "v3":
                turn_tier = (
                    EffortTier.EXPLORE
                    if (
                        turn_idx == 0
                        and len(files_read) == 0
                        and not finalizing_this_turn
                        and not is_final_turn
                    )
                    else decode.effort_tier
                )
            else:
                turn_tier = (
                    EffortTier.STANDARD
                    if (finalizing_this_turn or is_final_turn)
                    else EffortTier.EXPLORE
                )
            turn_decode = decode.model_copy(update={"effort_tier": turn_tier})
            # Preserve typed submission tool schemas on force_finalize and final turns.
            turn_tools = (
                (submit_tools or None) if (finalizing_this_turn or is_final_turn) else active_tools
            )

            if self.config.enable_think_guard:
                parsed, resp = run_with_think_guard(
                    backend,
                    adapter,
                    messages,
                    decode=turn_decode,
                    config=self.config.think_budget,
                    telemetry=telemetry,
                    tools=turn_tools,
                    adapter_name=adapter_name,
                )
            else:
                effort = adapter.resolve_reasoning_effort(turn_tier, for_vllm_api=True)
                eff_decode = turn_decode.model_copy(
                    update={"reasoning_effort": effort.get("reasoning_effort")}
                )
                resp = backend.generate(
                    messages,
                    decode=eff_decode,
                    tools=turn_tools,
                    adapter_name=adapter_name,
                )
                parsed = adapter.parse_output(resp.raw_text, resp.raw_token_ids)

            step = AuditAgentStep(
                turn_idx=turn_idx,
                think_text=parsed.think_text,
                think_tokens=parsed.think_tokens,
                think_closed=parsed.think_closed,
                tool_calls=parsed.tool_calls,
                compaction_triggered=did_compact,
                assistant_text=parsed.content,
                latency_ms=resp.latency_ms,
            )
            messages.append({"role": "assistant", "content": resp.raw_text})

            if not parsed.tool_calls:
                repair_res = extract_and_repair_json(parsed.content)
                if repair_res.repaired and repair_res.data is not None:
                    telemetry.schema_repairs += 1
                if isinstance(repair_res.data, dict):
                    final_output = repair_res.data
                    completed = True
                    terminated_reason = "loop_forced_finalize" if force_finalize else "submitted"
                steps.append(step)
                break

            remaining = task.max_turns - turn_idx - 1
            for call in parsed.tool_calls:
                telemetry.tool_calls += 1

                # Repair raw JSON string arguments if the model emitted slightly malformed JSON.
                call_args = dict(call.arguments)
                if not call.schema_valid and call.raw_arguments and self.config.enable_json_repair:
                    repaired_args = extract_and_repair_json(call.raw_arguments)
                    if isinstance(repaired_args.data, dict):
                        call_args = repaired_args.data
                        call.arguments = call_args
                        call.schema_valid = True
                        call.repaired = True
                        telemetry.schema_repairs += 1

                # Unwrap invoke_tool first so submission tools & loop checks see the real target.
                effective_name = (
                    str(call_args.get("tool_name", call.name))
                    if call.name == "invoke_tool"
                    else call.name
                )
                effective_args = (
                    call_args.get("arguments", {})
                    if call.name == "invoke_tool" and isinstance(call_args.get("arguments"), dict)
                    else call_args
                )

                if is_submission_tool(effective_name):
                    # Harness v3 zero-oracle-peeking pre-submit guard: reject a blind 0-file-read
                    # submission once before final turn so the agent inspects workspace code first.
                    if (
                        self.config.harness_version == "v3"
                        and len(files_read) == 0
                        and zero_read_submit_nudges == 0
                        and not finalizing_this_turn
                        and not is_final_turn
                    ):
                        zero_read_submit_nudges += 1
                        guard_msg = (
                            "[HARNESS_GROUNDING_GUARD] Read at least one relevant "
                            "source/manifest file before submitting."
                        )
                        step.tool_outputs.append(
                            {
                                "blocked_by_grounding_guard": True,
                                "reason": "zero_files_read_before_submit",
                            }
                        )
                        messages.append(
                            adapter.map_tool_response_message(call.call_id, call.name, guard_msg)
                        )
                        continue
                    final_output = dict(effective_args)
                    completed = True
                    terminated_reason = "loop_forced_finalize" if force_finalize else "submitted"
                    step.tool_outputs.append({"status": "submitted", "tool": effective_name})
                    break

                decision = loop_breaker.check_call(
                    effective_name,
                    effective_args,
                    remaining_turns=remaining,
                    state_summary=board.render_compact(),
                )
                if decision.blocked:
                    telemetry.loops_intercepted += 1
                    step.loop_intercepted = True
                    step.tool_outputs.append(
                        {"blocked_by_loop_breaker": True, "reason": decision.reason}
                    )
                    messages.append(
                        adapter.map_tool_response_message(
                            call.call_id,
                            call.name,
                            decision.intervention_message or "[HARNESS_LOOP_INTERVENTION]",
                        )
                    )
                    if decision.force_finalize:
                        force_finalize = True
                        break
                    continue

                if sandbox is not None:
                    output = sandbox.execute(call.name, call_args, tool_executor)
                else:
                    assert retriever is not None
                    output = retriever.execute(call.name, call_args, tool_executor)

                step.tool_outputs.append(output)
                loop_breaker.record_observation(effective_name, effective_args, output)
                board.record_tool_result(effective_name, effective_args, output)
                if output.get("ok", True):
                    raw_path = effective_args.get("path") or effective_args.get("file")
                    if isinstance(raw_path, str):
                        norm_path = raw_path.strip()
                        while norm_path.startswith("./"):
                            norm_path = norm_path[2:]
                        norm_path = norm_path.lstrip("/")
                        if norm_path and norm_path not in files_read:
                            files_read.append(norm_path)

                wrapped_out, out_neutralized = _format_tool_output(output, isolate=True)
                telemetry.injection_blocks += out_neutralized
                messages.append(
                    adapter.map_tool_response_message(call.call_id, call.name, wrapped_out)
                )

            steps.append(step)
            if completed or finalizing_this_turn:
                if not completed and finalizing_this_turn:
                    terminated_reason = "loop_forced_finalize"
                break

        trajectory = AuditAgentTrajectory(
            sample_id=task.sample_id,
            steps=steps,
            final_output=final_output,
            files_read=files_read,
            completed=completed,
            terminated_reason=terminated_reason,
        )
        return trajectory, telemetry


def create_openai_harness_proxy(
    backend_url: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8088,
    config: HarnessConfig | None = None,
    timeout_seconds: float = 180.0,
) -> ThreadingHTTPServer:
    """Lightweight OpenAI-compatible HTTP proxy applying Tenon's defensive harness controls."""
    cfg = config or HarnessConfig()
    base_url = backend_url.rstrip("/")

    class _TenonProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {"status": "ok", "harness": "tenon", "tool_mode": cfg.tool_mode},
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "Unsupported endpoint"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            t0 = time.perf_counter()
            messages = list(payload.get("messages", []))
            compactor = ContextCompactor(
                keep_recent_turns=cfg.keep_recent_turns,
                max_stale_tool_chars=cfg.max_stale_tool_chars,
                compaction_char_threshold=cfg.compaction_char_threshold,
            )
            messages, cleared = compactor.clear_stale_tool_results(messages)
            payload["messages"] = messages

            if "max_tokens" not in payload:
                payload["max_tokens"] = cfg.think_budget.max_new_tokens

            try:
                # Bypass system HTTP/SOCKS proxies for loopback upstreams (e.g. local/Colab vLLM).
                is_loopback = any(
                    base_url.startswith(prefix)
                    for prefix in ("http://127.0.0.1", "http://localhost", "http://[::1]")
                )
                with httpx.Client(timeout=timeout_seconds, trust_env=not is_loopback) as client:
                    upstream = client.post(f"{base_url}/chat/completions", json=payload)
                    resp_json = upstream.json()
                    status = upstream.status_code
            except Exception as exc:
                self._send_json(502, {"error": f"Backend proxy error: {exc}"})
                return

            if status == 200 and cfg.enable_json_repair:
                for choice in resp_json.get("choices", []):
                    msg = choice.get("message", {})
                    content = msg.get("content")
                    if isinstance(content, str) and payload.get("response_format"):
                        res = extract_and_repair_json(content)
                        if res.repaired and res.data is not None:
                            msg["content"] = json.dumps(res.data, ensure_ascii=False)

            resp_json["tenon_harness_meta"] = {
                "tool_results_cleared": cleared,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            self._send_json(status, resp_json)

    return ThreadingHTTPServer((host, port), _TenonProxyHandler)
