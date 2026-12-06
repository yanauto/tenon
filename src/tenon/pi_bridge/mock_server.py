from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass(frozen=True)
class MockToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class MockTurnResponse:
    content: str = ""
    tool_calls: tuple[MockToolCall, ...] = field(default_factory=tuple)
    finish_reason: str | None = None

    def resolved_finish_reason(self) -> str:
        if self.finish_reason is not None:
            return self.finish_reason
        return "tool_calls" if self.tool_calls else "stop"


TurnHandler = Callable[[dict[str, Any], int], MockTurnResponse]


class MockOpenAIServer:
    """Loopback-only OpenAI Chat Completions mock server (SSE + JSON) for deterministic Pi tests."""

    def __init__(
        self,
        handler: TurnHandler,
        *,
        model_id: str = "mock-tenon-model",
    ) -> None:
        self._handler = handler
        self.model_id = model_id
        self._lock = threading.Lock()
        self.recorded_requests: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("MockOpenAIServer has not been started.")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> MockOpenAIServer:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/v1/models":
                    payload = json.dumps(
                        {
                            "object": "list",
                            "data": [{"id": parent.model_id, "object": "model"}],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path.rstrip("/") != "/v1/chat/completions":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                raw_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(raw_len)
                try:
                    req_json = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    err = json.dumps({"error": {"message": f"Invalid JSON: {exc}"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                with parent._lock:
                    turn_idx = len(parent.recorded_requests)
                    parent.recorded_requests.append(req_json)

                turn_resp = parent._handler(req_json, turn_idx)
                created = int(time.time())
                comp_id = f"chatcmpl-tenon-mock-{turn_idx}"
                model_name = str(req_json.get("model") or parent.model_id)
                finish_reason = turn_resp.resolved_finish_reason()

                if req_json.get("stream"):
                    chunks = _build_sse_chunks(
                        comp_id=comp_id,
                        created=created,
                        model_name=model_name,
                        turn_resp=turn_resp,
                        finish_reason=finish_reason,
                    )
                    body = "".join(chunks).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return

                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": turn_resp.content or None,
                }
                if turn_resp.tool_calls:
                    message["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in turn_resp.tool_calls
                    ]
                resp_payload = json.dumps(
                    {
                        "id": comp_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 128,
                            "completion_tokens": 32,
                            "total_tokens": 160,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Connection", "close")
                self.send_header("Content-Length", str(len(resp_payload)))
                self.end_headers()
                self.wfile.write(resp_payload)

        # Bind strictly to 127.0.0.1 ephemeral port so mock never exposes a network interface.
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> MockOpenAIServer:
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()


def _build_sse_chunks(
    *,
    comp_id: str,
    created: int,
    model_name: str,
    turn_resp: MockTurnResponse,
    finish_reason: str,
) -> list[str]:
    frames: list[str] = []

    def _emit(
        delta: dict[str, Any], fin: str | None = None, usage: dict[str, int] | None = None
    ) -> None:
        payload: dict[str, Any] = {
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
        }
        if usage is not None:
            payload["usage"] = usage
        frames.append(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")

    if turn_resp.content:
        _emit({"role": "assistant", "content": turn_resp.content})
    else:
        _emit({"role": "assistant"})

    if turn_resp.tool_calls:
        for idx, tc in enumerate(turn_resp.tool_calls):
            _emit(
                {
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                    ]
                }
            )

    _emit(
        {},
        fin=finish_reason,
        usage={"prompt_tokens": 128, "completion_tokens": 32, "total_tokens": 160},
    )
    frames.append("data: [DONE]\n\n")
    return frames
