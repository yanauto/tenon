from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from tenon.core.interfaces import GenerationResponse, ModelAdapter
from tenon.core.schemas import DecodeParams, EffortTier

_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


def _format_openai_tool_calls_as_xml(tool_calls: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        param_lines: list[str] = []
        if isinstance(args_obj, dict):
            for k, v in args_obj.items():
                val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                param_lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
        inner = "\n".join(param_lines)
        blocks.append(f"<tool_call>\n<function={name}>\n{inner}\n</function>\n</tool_call>")
    return "\n".join(blocks)


def _extract_generation_response(
    payload: dict[str, Any],
    *,
    latency_ms: float,
) -> GenerationResponse:
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"vLLM response missing choices: {payload}")
    choice = choices[0]
    message = choice.get("message") or {}
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = message.get("content") or ""
    tool_calls = message.get("tool_calls") or []
    finish_reason = str(choice.get("finish_reason") or "stop")

    parts: list[str] = []
    if reasoning:
        # Preserve unclosed <think> when generation hit max_tokens mid-reasoning so
        # parse_qwen_output -> think_closed=False and tenon diagnose tracks overflows.
        if finish_reason == "length" and not content and not tool_calls:
            parts.append(f"<think>\n{reasoning}")
        else:
            parts.append(f"<think>\n{reasoning}\n</think>\n")
    if content:
        parts.append(str(content))
    if tool_calls:
        xml_calls = _format_openai_tool_calls_as_xml(tool_calls)
        if xml_calls:
            parts.append(xml_calls)
    raw_text = "\n".join(p for p in parts if p) if len(parts) > 1 else "".join(parts)

    usage = payload.get("usage") or {}
    return GenerationResponse(
        raw_text=raw_text,
        raw_token_ids=None,
        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        finish_reason=finish_reason,
        latency_ms=max(0.0, latency_ms),
    )


class VLLMClient:
    """OpenAI-compatible vLLM client implementing InferenceBackend with dynamic LoRA routing."""

    def __init__(
        self,
        base_url: str,
        *,
        default_model: str | None = None,
        model: str | None = None,
        adapter: ModelAdapter | None = None,
        api_key: str = "EMPTY",
        timeout_s: float = 300.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.5,
        trust_env: bool | None = None,
    ) -> None:
        resolved_model = default_model or model
        if not resolved_model:
            raise ValueError("Must provide either `default_model` or `model`.")
        self.base_url = base_url.rstrip("/")
        self.default_model = resolved_model
        self.adapter = adapter
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        if trust_env is None:
            # Never route loopback vLLM calls through host SOCKS/HTTP proxies.
            self.trust_env = not any(
                host in self.base_url for host in ("127.0.0.1", "localhost", "[::1]")
            )
        else:
            self.trust_env = trust_env

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def build_request_body(
        self,
        messages: list[dict[str, Any]],
        *,
        decode: DecodeParams,
        tools: list[dict[str, Any]] | None = None,
        adapter_name: str | None = None,
    ) -> dict[str, Any]:
        # Dynamic vLLM --enable-lora routing: adapter_name selects LoRA module; None hits base.
        model_field = adapter_name or self.default_model
        body: dict[str, Any] = {
            "model": model_field,
            "messages": messages,
            "temperature": decode.temperature,
            "top_p": decode.top_p,
            "max_tokens": decode.max_new_tokens,
            "seed": decode.seed,
        }
        if tools:
            body["tools"] = tools

        chat_template_kwargs: dict[str, Any] = {"preserve_thinking": True}
        if self.adapter is not None:
            resolved_api = self.adapter.resolve_reasoning_effort(
                decode.effort_tier, for_vllm_api=True
            )
            resolved_tpl = self.adapter.resolve_reasoning_effort(
                decode.effort_tier, for_vllm_api=False
            )
            if "enable_thinking" in resolved_api:
                chat_template_kwargs["enable_thinking"] = resolved_api["enable_thinking"]
            if "reasoning_effort" in resolved_api:
                api_effort = resolved_api["reasoning_effort"]
                body["reasoning_effort"] = api_effort
                # Never leak OpenAI-only "none" into chat_template_kwargs: Qwen4's
                # encoding_qwen4.py raises ValueError on "none" (top-level only).
                if api_effort != "none":
                    tpl_effort = resolved_tpl.get("reasoning_effort", api_effort)
                    if tpl_effort != "none":
                        chat_template_kwargs["reasoning_effort"] = tpl_effort
        elif decode.reasoning_effort:
            body["reasoning_effort"] = decode.reasoning_effort
            if decode.reasoning_effort != "none":
                chat_template_kwargs["reasoning_effort"] = decode.reasoning_effort
        elif decode.effort_tier == EffortTier.OFF:
            chat_template_kwargs["enable_thinking"] = False

        body["chat_template_kwargs"] = chat_template_kwargs
        return body

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        decode: DecodeParams,
        tools: list[dict[str, Any]] | None = None,
        adapter_name: str | None = None,
    ) -> GenerationResponse:
        body = self.build_request_body(
            messages, decode=decode, tools=tools, adapter_name=adapter_name
        )
        url = f"{self.base_url}/chat/completions"
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout_s, trust_env=self.trust_env) as client:
            for attempt in range(self.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    resp = client.post(url, headers=self._headers(), json=body)
                    if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                        time.sleep(self.backoff_base_s * (2**attempt))
                        continue
                    resp.raise_for_status()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return _extract_generation_response(resp.json(), latency_ms=elapsed_ms)
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_exc = exc
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if status is not None and status not in _RETRYABLE_STATUS:
                        raise
                    if attempt < self.max_retries:
                        time.sleep(self.backoff_base_s * (2**attempt))
                        continue
                    raise
        raise RuntimeError(f"vLLM request failed after retries: {last_exc}")

    async def agenerate(
        self,
        messages: list[dict[str, Any]],
        *,
        decode: DecodeParams,
        tools: list[dict[str, Any]] | None = None,
        adapter_name: str | None = None,
    ) -> GenerationResponse:
        body = self.build_request_body(
            messages, decode=decode, tools=tools, adapter_name=adapter_name
        )
        url = f"{self.base_url}/chat/completions"
        last_exc: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout_s, trust_env=self.trust_env) as client:
            for attempt in range(self.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    resp = await client.post(url, headers=self._headers(), json=body)
                    if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                        await asyncio.sleep(self.backoff_base_s * (2**attempt))
                        continue
                    resp.raise_for_status()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return _extract_generation_response(resp.json(), latency_ms=elapsed_ms)
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_exc = exc
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if status is not None and status not in _RETRYABLE_STATUS:
                        raise
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.backoff_base_s * (2**attempt))
                        continue
                    raise
        raise RuntimeError(f"Async vLLM request failed after retries: {last_exc}")

    def list_models(self) -> list[str]:
        with httpx.Client(timeout=15.0, trust_env=self.trust_env) as client:
            resp = client.get(f"{self.base_url}/models", headers=self._headers())
            resp.raise_for_status()
            data = resp.json().get("data") or []
            return [str(m.get("id")) for m in data if m.get("id")]

    def wait_until_ready(self, *, timeout_s: float = 300.0, poll_s: float = 2.0) -> list[str]:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                models = self.list_models()
                if models:
                    return models
            except Exception as exc:
                last_err = exc
            time.sleep(poll_s)
        raise TimeoutError(
            f"vLLM server at {self.base_url} not ready within {timeout_s}s: {last_err}"
        )
