from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from tenon.core.interfaces import InferenceBackend
from tenon.core.schemas import DecodeParams, EffortTier
from tenon.inference import VLLMClient
from tenon.inference.vllm_client import _extract_generation_response
from tenon.models import Qwen4Adapter, Qwen38Adapter


class _FakeVLLMState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.fail_next_503: int = 0


def _start_fake_vllm() -> tuple[ThreadingHTTPServer, _FakeVLLMState, str]:
    state = _FakeVLLMState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps(
                    {"data": [{"id": "Qwen/Qwen4-35B-A3B-FP8"}, {"id": "tenon_lora"}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            state.requests.append(payload)

            if state.fail_next_503 > 0:
                state.fail_next_503 -= 1
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":"busy"}')
                return

            model_used = payload["model"]
            resp = {
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": f"Checked via {model_used}.",
                            "content": '{"verdict": "FP"}',
                            "tool_calls": [],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 17},
            }
            body = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return server, state, f"http://127.0.0.1:{port}/v1"


def test_vllm_client_routing_effort_and_retries() -> None:
    server, state, url = _start_fake_vllm()
    try:
        adapter4 = Qwen4Adapter()
        client = VLLMClient(
            url,
            default_model="Qwen/Qwen4-35B-A3B-FP8",
            adapter=adapter4,
            backoff_base_s=0.01,
        )
        assert isinstance(client, InferenceBackend)
        assert "tenon_lora" in client.wait_until_ready(timeout_s=5.0, poll_s=0.1)

        # Base model call with STANDARD -> Qwen4 'high'.
        resp_base = client.generate(
            [{"role": "user", "content": "Analyze"}],
            decode=DecodeParams(effort_tier=EffortTier.STANDARD),
            adapter_name=None,
        )
        assert state.requests[-1]["model"] == "Qwen/Qwen4-35B-A3B-FP8"
        assert state.requests[-1]["reasoning_effort"] == "high"
        assert resp_base.prompt_tokens == 42
        assert resp_base.completion_tokens == 17
        parsed = adapter4.parse_output(resp_base.raw_text)
        assert parsed.think_closed is True
        assert "Qwen4-35B-A3B-FP8" in parsed.think_text
        assert parsed.content == '{"verdict": "FP"}'

        # Adapter routing with OFF -> Qwen4 vLLM API 'none' + transient 503 retry recovery.
        state.fail_next_503 = 1
        resp_lora = client.generate(
            [{"role": "user", "content": "Analyze"}],
            decode=DecodeParams(effort_tier=EffortTier.OFF),
            adapter_name="tenon_lora",
        )
        assert state.requests[-1]["model"] == "tenon_lora"
        assert state.requests[-1]["reasoning_effort"] == "none"
        # "none" must NEVER leak into chat_template_kwargs (encoding_qwen4.py raises ValueError).
        assert "reasoning_effort" not in state.requests[-1]["chat_template_kwargs"]
        assert "tenon_lora" in resp_lora.raw_text
    finally:
        server.shutdown()
        server.server_close()


def test_vllm_client_effort_off_payloads_all_modes() -> None:
    msgs = [{"role": "user", "content": "Audit"}]

    # Qwen4 EffortTier.OFF: top-level "none" only; never leaked into chat_template_kwargs.
    c4 = VLLMClient("http://127.0.0.1:8000/v1", model="Qwen/Qwen4-35B-A3B", adapter=Qwen4Adapter())
    b4_off = c4.build_request_body(msgs, decode=DecodeParams(effort_tier=EffortTier.OFF))
    assert b4_off["reasoning_effort"] == "none"
    assert "reasoning_effort" not in b4_off["chat_template_kwargs"]
    assert b4_off["chat_template_kwargs"]["preserve_thinking"] is True

    b4_std = c4.build_request_body(msgs, decode=DecodeParams(effort_tier=EffortTier.STANDARD))
    assert b4_std["reasoning_effort"] == "high"
    assert b4_std["chat_template_kwargs"]["reasoning_effort"] == "high"

    # Qwen3.8 EffortTier.OFF: enable_thinking=False and no reasoning_effort key.
    c38 = VLLMClient("http://127.0.0.1:8000/v1", model="Qwen/Qwen3.8-27B", adapter=Qwen38Adapter())
    b38_off = c38.build_request_body(msgs, decode=DecodeParams(effort_tier=EffortTier.OFF))
    assert "reasoning_effort" not in b38_off
    assert b38_off["chat_template_kwargs"]["enable_thinking"] is False

    # Adapter-less fallback: EffortTier.OFF defaults enable_thinking=False; "none" never leaks.
    c_none = VLLMClient("http://127.0.0.1:8000/v1", model="generic-model", adapter=None)
    bn_off = c_none.build_request_body(msgs, decode=DecodeParams(effort_tier=EffortTier.OFF))
    assert "reasoning_effort" not in bn_off
    assert bn_off["chat_template_kwargs"]["enable_thinking"] is False

    bn_explicit_none = c_none.build_request_body(
        msgs, decode=DecodeParams(effort_tier=EffortTier.OFF, reasoning_effort="none")
    )
    assert bn_explicit_none["reasoning_effort"] == "none"
    assert "reasoning_effort" not in bn_explicit_none["chat_template_kwargs"]


def test_vllm_extract_preserves_unclosed_think_on_length_overflow() -> None:
    payload = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Still analyzing deep call graph...",
                    "content": "",
                    "tool_calls": [],
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 4096},
    }
    resp = _extract_generation_response(payload, latency_ms=123.4)
    assert resp.finish_reason == "length"
    parsed = Qwen4Adapter().parse_output(resp.raw_text)
    assert parsed.think_closed is False
    assert "deep call graph" in parsed.think_text
    assert parsed.content == ""


@pytest.mark.asyncio
async def test_vllm_client_async_qwen38_effort_mapping() -> None:
    server, state, url = _start_fake_vllm()
    try:
        adapter38 = Qwen38Adapter()
        client = VLLMClient(
            url,
            default_model="Qwen/Qwen3.8-27B",
            adapter=adapter38,
            backoff_base_s=0.01,
        )
        resp = await client.agenerate(
            [{"role": "user", "content": "Check CWE-89"}],
            decode=DecodeParams(effort_tier=EffortTier.STANDARD),
        )
        assert state.requests[-1]["reasoning_effort"] == "medium"
        assert state.requests[-1]["chat_template_kwargs"]["enable_thinking"] is True
        assert resp.finish_reason == "stop"
    finally:
        server.shutdown()
        server.server_close()
