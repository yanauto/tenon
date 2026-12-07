from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from tenon.core.schemas import DecodeParams
from tenon.inference.vllm_client import VLLMClient

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "colab" / "vllm_loopback_bridge.py"
_SPEC = importlib.util.spec_from_file_location("vllm_loopback_bridge", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
bridge_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["vllm_loopback_bridge"] = bridge_mod
_SPEC.loader.exec_module(bridge_mod)


class _MockVLLMServer:
    """Loopback-only mock vLLM server supporting Base + LoRA models, SSE streaming, and timeouts."""

    def __init__(self) -> None:
        self.seen_models: list[str] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    payload = {
                        "object": "list",
                        "data": [
                            {"id": "Qwen/Qwen3.8-27B", "object": "model"},
                            {"id": "q38_r3_knots_s080", "object": "model"},
                        ],
                    }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == "/health":
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                model = str(body.get("model") or "")
                with parent._lock:
                    parent.seen_models.append(model)

                if self.path == "/v1/slow":
                    time.sleep(0.8)
                    raw = b'{"ok": true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    chunks = [
                        {
                            "id": "cmpl-stream-1",
                            "object": "chat.completion.chunk",
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": f"[{model}] "}}],
                        },
                        {
                            "id": "cmpl-stream-1",
                            "object": "chat.completion.chunk",
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": "streamed-ok"}}],
                        },
                    ]
                    for ch in chunks:
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                resp = {
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"routed:{model}",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def test_loopback_and_isolation_guards() -> None:
    assert bridge_mod.validate_loopback_host("127.0.0.1") == "127.0.0.1"
    assert bridge_mod.validate_loopback_host("localhost") == "localhost"
    assert bridge_mod.validate_loopback_host("::1") == "::1"

    for bad_host in ("", "0.0.0.0", "10.0.0.1", "192.168.1.5", "example.com"):
        with pytest.raises(bridge_mod.BridgeConfigError):
            bridge_mod.validate_loopback_host(bad_host)

    for bad_url in (
        "http://0.0.0.0:8000",
        "https://public.example.com/v1",
        "ftp://127.0.0.1:8000",
    ):
        with pytest.raises(bridge_mod.BridgeConfigError):
            bridge_mod.validate_loopback_url(bad_url)

    with pytest.raises(bridge_mod.BridgeConfigError):
        bridge_mod.validate_colab_cli_isolation(colab_bin="colab-alt")
    with pytest.raises(bridge_mod.BridgeConfigError):
        bridge_mod.validate_colab_cli_isolation(
            colab_bin="colab", colab_config="sessions-alt.json"
        )


def test_ssh_pubkey_validation_rejects_rsa_and_accepts_ed25519(tmp_path: Path) -> None:
    ed_priv = tmp_path / "id_ed25519"
    ed_pub = tmp_path / "id_ed25519.pub"
    ed_priv.write_text("DUMMY_PRIV_NOT_SENT", encoding="utf-8")
    ed_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey user@host\n", encoding="utf-8")

    pub, priv = bridge_mod.validate_ssh_pubkey_path(str(ed_priv))
    assert pub == ed_pub
    assert priv == ed_priv

    rsa_pub = tmp_path / "id_rsa.pub"
    rsa_pub.write_text("ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABgTest user@host\n", encoding="utf-8")
    with pytest.raises(bridge_mod.BridgeConfigError, match="RSA"):
        bridge_mod.validate_ssh_pubkey_path(str(rsa_pub))


def test_verify_colab_session_exists_fail_closed_and_exact_token() -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs["env"]["WEBSOCKET_CLIENT_CA_BUNDLE"] == "/tmp/fake-ca.pem"
        assert kwargs["env"]["REQUESTS_CA_BUNDLE"] == "/tmp/fake-ca.pem"
        assert kwargs["env"]["SSL_CERT_FILE"] == "/tmp/fake-ca.pem"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="│ tenon-q38-gguf │ A100 │ running │\n",
            stderr="",
        )

    bridge_mod.verify_colab_session_exists(
        session="tenon-q38-gguf", ca_bundle="/tmp/fake-ca.pem", runner=fake_run
    )
    # Prefix collision must NOT pass (prevents accidental auto-creation of a new VM).
    with pytest.raises(bridge_mod.BridgeConfigError, match="not found"):
        bridge_mod.verify_colab_session_exists(
            session="tenon-q38", ca_bundle="/tmp/fake-ca.pem", runner=fake_run
        )

    def fake_run_bracketed(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=(
                "[tenon-q4-bench] gpu-a100-hm-1 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
                "[tenon-q38-gguf] gpu-a100-hm-2 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
            ),
            stderr="",
        )

    bridge_mod.verify_colab_session_exists(
        session="tenon-q38-gguf", ca_bundle="/tmp/fake-ca.pem", runner=fake_run_bracketed
    )
    with pytest.raises(bridge_mod.BridgeConfigError, match="not found"):
        bridge_mod.verify_colab_session_exists(
            session="tenon-q38", ca_bundle="/tmp/fake-ca.pem", runner=fake_run_bracketed
        )


def test_build_colab_and_hub_tunnel_cmds_enforces_zero_privkey_upload_and_loopback(
    tmp_path: Path,
) -> None:
    ed_priv = tmp_path / "id_ed25519"
    ed_pub = tmp_path / "id_ed25519.pub"
    ed_priv.write_text("LOCAL_ONLY", encoding="utf-8")
    ed_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey user@host\n", encoding="utf-8")

    cmd = bridge_mod.build_colab_tunnel_cmd(
        session="tenon-q38-gguf",
        local_port=18000,
        remote_port=8000,
        ca_bundle="/etc/ssl/cert.pem",
        identity_pub=ed_pub,
        identity_priv=ed_priv,
    )
    assert cmd[:4] == ["ssh", "-N", "-T", "-L"]
    assert "127.0.0.1:18000:127.0.0.1:8000" in cmd
    assert "BatchMode=yes" in cmd
    assert "ExitOnForwardFailure=yes" in cmd

    proxy_opts = [arg for arg in cmd if arg.startswith("ProxyCommand=")]
    assert len(proxy_opts) == 1
    proxy = proxy_opts[0]
    assert "REQUESTS_CA_BUNDLE=/etc/ssl/cert.pem" in proxy
    assert "SSL_CERT_FILE=/etc/ssl/cert.pem" in proxy
    assert "WEBSOCKET_CLIENT_CA_BUNDLE=/etc/ssl/cert.pem" in proxy
    assert "--proxy-mode" in proxy
    assert "--rm" not in proxy
    # Colab ProxyCommand receives ONLY the .pub key; private key stays strictly local to `ssh -i`.
    assert str(ed_pub) in proxy
    assert cmd[cmd.index("-i") + 1] == str(ed_priv)

    hub_cmd = bridge_mod.build_hub_reverse_tunnel_cmd(
        hub_ssh_host="hub", hub_port=8019, local_port=8019
    )
    assert hub_cmd[:4] == ["ssh", "-N", "-T", "-R"]
    assert "127.0.0.1:8019:127.0.0.1:8019" in hub_cmd
    assert hub_cmd[-1] == "hub"


def test_loopback_http_bridge_multimodel_lora_streaming_timeout_and_teardown() -> None:
    mock_vllm = _MockVLLMServer()
    upstream = mock_vllm.start()
    try:
        with bridge_mod.VLLMLoopbackBridgeServer(
            upstream_url=upstream,
            listen_host="127.0.0.1",
            listen_port=0,
            model_aliases={
                "base": "Qwen/Qwen3.8-27B",
                "tenon": "q38_r3_knots_s080",
            },
            request_timeout_s=0.3,
        ) as bridge:
            base_url = bridge.base_url
            with httpx.Client(trust_env=False, timeout=5.0) as client:
                # 1. Health endpoint reports upstream healthy + upstream models + aliases.
                health = client.get(f"{base_url}/bridge/health")
                assert health.status_code == 200
                h_json = health.json()
                assert h_json["status"] == "ok"
                assert "Qwen/Qwen3.8-27B" in h_json["upstream_models"]
                assert "q38_r3_knots_s080" in h_json["upstream_models"]

                # 2. /v1/models lists both upstream models and configured aliases.
                models_resp = client.get(f"{base_url}/v1/models")
                assert models_resp.status_code == 200
                model_ids = {m["id"] for m in models_resp.json()["data"]}
                assert {"Qwen/Qwen3.8-27B", "q38_r3_knots_s080", "base", "tenon"}.issubset(
                    model_ids
                )

                # 3. Direct Base vs Tenon LoRA routing via real Tenon VLLMClient.
                vllm_client = VLLMClient(
                    base_url=f"{base_url}/v1",
                    default_model="Qwen/Qwen3.8-27B",
                )
                r_base = vllm_client.generate(
                    [{"role": "user", "content": "hi"}], decode=DecodeParams()
                )
                r_lora = vllm_client.generate(
                    [{"role": "user", "content": "hi"}],
                    decode=DecodeParams(),
                    adapter_name="q38_r3_knots_s080",
                )
                r_alias = vllm_client.generate(
                    [{"role": "user", "content": "hi"}],
                    decode=DecodeParams(),
                    adapter_name="tenon",
                )
                assert r_base.raw_text == "routed:Qwen/Qwen3.8-27B"
                assert r_lora.raw_text == "routed:q38_r3_knots_s080"
                assert r_alias.raw_text == "routed:q38_r3_knots_s080"

                # 4. SSE streaming (`stream: true`) forwards chunks unbuffered.
                collected: list[str] = []
                with client.stream(
                    "POST",
                    f"{base_url}/v1/chat/completions",
                    json={
                        "model": "tenon",
                        "stream": True,
                        "messages": [{"role": "user", "content": "stream please"}],
                    },
                ) as s_resp:
                    assert s_resp.status_code == 200
                    assert "text/event-stream" in s_resp.headers.get("content-type", "")
                    for line in s_resp.iter_lines():
                        if line:
                            collected.append(line)
                joined = "\n".join(collected)
                assert "[q38_r3_knots_s080] " in joined
                assert "streamed-ok" in joined
                assert "data: [DONE]" in joined
                assert bridge.metrics.stream_requests_total == 1
                assert bridge.metrics.active_streams == 0

                # 5. Slow upstream request returns clean 504 bridge_timeout.
                slow_resp = client.post(
                    f"{base_url}/v1/slow",
                    json={"model": "base"},
                )
                assert slow_resp.status_code == 504
                assert slow_resp.json()["error"]["type"] == "bridge_timeout"

            bound_port = bridge.bound_port

        # 6. Clean teardown: port is released and refuses connections immediately.
        with pytest.raises(OSError):
            with socket.create_connection(("127.0.0.1", bound_port), timeout=0.5):
                pass
    finally:
        mock_vllm.stop()


def test_bridge_reports_degraded_and_502_when_upstream_down() -> None:
    dead_port = bridge_mod.find_free_loopback_port()
    with bridge_mod.VLLMLoopbackBridgeServer(
        upstream_url=f"http://127.0.0.1:{dead_port}",
        listen_host="127.0.0.1",
        listen_port=0,
        connect_timeout_s=0.5,
        request_timeout_s=0.5,
    ) as bridge:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            health = client.get(f"{bridge.base_url}/bridge/health")
            assert health.status_code == 503
            assert health.json()["status"] == "degraded"

            res = client.post(
                f"{bridge.base_url}/v1/chat/completions",
                json={"model": "base", "messages": []},
            )
            assert res.status_code == 502
            assert res.json()["error"]["type"] == "bridge_upstream_error"


def test_supervised_process_teardown_and_auto_reconnect() -> None:
    # Auto-reconnect restarts a process that exits early and terminates cleanly on stop().
    sup = bridge_mod.SupervisedProcess(
        name="quick-exit",
        cmd=[sys.executable, "-c", "import time; time.sleep(0.05)"],
        auto_reconnect=True,
        max_backoff_s=1.0,
    )
    sup.start()
    try:
        deadline = time.monotonic() + 3.0
        while sup.restarts < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert sup.restarts >= 1
    finally:
        sup.stop()
    assert sup.is_running() is False


def test_real_pi_headless_streams_sse_and_lora_alias_through_bridge(tmp_path: Path) -> None:
    import shutil

    if shutil.which("pi") is None:
        pytest.skip("pi CLI not installed")

    from tenon.pi_bridge.mock_server import MockOpenAIServer, MockTurnResponse
    from tenon.pi_bridge.runner import PiBridgeConfig, run_pi_headless

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "hello.txt").write_text("hi\n", encoding="utf-8")

    with MockOpenAIServer(
        lambda req, turn: MockTurnResponse(content="Bridge SSE verified!")
    ) as mock:
        with bridge_mod.VLLMLoopbackBridgeServer(
            upstream_url=mock.base_url.removesuffix("/v1"),
            listen_host="127.0.0.1",
            listen_port=0,
            model_aliases={"tenon-lora": "q38_r3_knots_s080"},
        ) as bridge:
            cfg = PiBridgeConfig(
                base_url=f"{bridge.base_url}/v1",
                model_id="tenon-lora",
                timeout_s=30,
            )
            res = run_pi_headless(repo, "Reply briefly.", cfg)
            assert res.exit_code == 0
            assert res.settled is True
            assert "Bridge SSE verified!" in res.final_assistant_text
            assert bridge.metrics.stream_requests_total == 1
            assert bridge.metrics.active_streams == 0
            assert bridge.metrics.errors_total == 0
            assert [r.get("model") for r in mock.recorded_requests] == ["q38_r3_knots_s080"]


def test_colab_jupyter_rpc_transport_sse_synthesis_with_real_pi_tool_calls(
    tmp_path: Path,
) -> None:
    import shutil

    if shutil.which("pi") is None:
        pytest.skip("pi CLI not installed")

    from tenon.pi_bridge.runner import PiBridgeConfig, run_pi_headless

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 42\n", encoding="utf-8")

    seen_rpc_requests: list[dict[str, Any]] = []
    turn_counter = {"n": 0}

    def fake_jupyter_rpc(
        method: str,
        path: str,
        headers: dict[str, str],
        body: bytes,
        timeout_s: float,
    ) -> Any:
        if method == "GET" and path == "/v1/models":
            return bridge_mod.UpstreamResponse(
                status_code=200,
                headers={"Content-Type": "application/json"},
                body=json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": "Qwen/Qwen4-35B-A3B-FP8", "object": "model"}],
                    }
                ).encode("utf-8"),
            )
        req = json.loads(body.decode("utf-8"))
        # RPC transport MUST have forced stream=False for uncorrupted JSON framing.
        assert req.get("stream") is False
        seen_rpc_requests.append(req)
        turn = turn_counter["n"]
        turn_counter["n"] += 1
        if turn == 0:
            payload = {
                "id": "chatcmpl-rpc-1",
                "created": 1700000000,
                "model": req["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Read app.py first.",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_read_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": "app.py"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            }
        else:
            payload = {
                "id": "chatcmpl-rpc-2",
                "created": 1700000001,
                "model": req["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Read VALUE=42 via Jupyter RPC bridge.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 12, "total_tokens": 92},
            }
        return bridge_mod.UpstreamResponse(
            status_code=200,
            headers={"Content-Type": "application/json"},
            body=json.dumps(payload).encode("utf-8"),
        )

    with bridge_mod.VLLMLoopbackBridgeServer(
        upstream_transport=fake_jupyter_rpc,
        upstream_label="colab-jupyter://tenon-q4-bench:127.0.0.1:8000",
        listen_host="127.0.0.1",
        listen_port=0,
        model_aliases={"tenon": "exp2c_knots_rft_tv_ps"},
    ) as bridge:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            health = client.get(f"{bridge.base_url}/bridge/health")
            assert health.status_code == 200
            assert health.json()["upstream_healthy"] is True

        cfg = PiBridgeConfig(
            base_url=f"{bridge.base_url}/v1",
            model_id="tenon",
            timeout_s=30,
        )
        res = run_pi_headless(repo, "Read app.py and report VALUE.", cfg)
        assert res.exit_code == 0
        assert res.settled is True
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].tool_name == "read"
        assert "VALUE=42" in res.final_assistant_text
        assert [r["model"] for r in seen_rpc_requests] == [
            "exp2c_knots_rft_tv_ps",
            "exp2c_knots_rft_tv_ps",
        ]
        assert bridge.metrics.stream_requests_total == 2
        assert bridge.metrics.active_streams == 0


def test_rewrite_payload_symmetric_reasoning_effort_and_max_tokens_cap() -> None:
    base_body = json.dumps(
        {
            "model": "Qwen/Qwen3.8-27B",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
        }
    ).encode("utf-8")
    lora_body = json.dumps(
        {
            "model": "q38_r3_knots_s080",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8192,
        }
    ).encode("utf-8")

    # 1. Qwen3.8 `off` translates to chat_template_kwargs.enable_thinking=False symmetrically.
    out_b, _, _ = bridge_mod.rewrite_request_model_payload(
        base_body,
        content_type="application/json",
        model_aliases={},
        default_reasoning_effort="off",
        default_max_tokens=2048,
        model_family="qwen38",
    )
    out_l, _, _ = bridge_mod.rewrite_request_model_payload(
        lora_body,
        content_type="application/json",
        model_aliases={},
        default_reasoning_effort="off",
        default_max_tokens=2048,
        model_family="qwen38",
    )
    pb, pl = json.loads(out_b), json.loads(out_l)
    assert pb["max_tokens"] == 2048
    assert pl["max_completion_tokens"] == 2048
    assert "reasoning_effort" not in pb and "reasoning_effort" not in pl
    assert pb["chat_template_kwargs"] == {"enable_thinking": False}
    assert pl["chat_template_kwargs"] == {"enable_thinking": False}

    # 2. Qwen3.8 `low` sets bounded reasoning_effort + enable_thinking=True.
    out_low, _, _ = bridge_mod.rewrite_request_model_payload(
        base_body,
        content_type="application/json",
        model_aliases={},
        default_reasoning_effort="low",
        default_max_tokens=1536,
        model_family="qwen38",
    )
    p_low = json.loads(out_low)
    assert p_low["max_tokens"] == 1536
    assert p_low["reasoning_effort"] == "low"
    assert p_low["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "low",
        "preserve_thinking": True,
    }

    # 3. Qwen4 `off` uses top-level reasoning_effort='none' without conflicting enable_thinking.
    q4_body = json.dumps(
        {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": True},
        }
    ).encode("utf-8")
    out_q4_off, _, _ = bridge_mod.rewrite_request_model_payload(
        q4_body,
        content_type="application/json",
        model_aliases={},
        default_reasoning_effort="off",
        default_max_tokens=2048,
        model_family="auto",
    )
    pq4 = json.loads(out_q4_off)
    assert pq4["max_tokens"] == 2048
    assert pq4["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in pq4

    # 4. Qwen4 normalizes `medium` -> `high` (never sending unsupported 'medium' to Qwen4).
    q4_med = json.dumps(
        {
            "model": "exp2c_knots_rft_tv_ps",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium",
        }
    ).encode("utf-8")
    out_q4_med, _, _ = bridge_mod.rewrite_request_model_payload(
        q4_med,
        content_type="application/json",
        model_aliases={},
        model_family="auto",
    )
    pq4m = json.loads(out_q4_med)
    assert pq4m["reasoning_effort"] == "high"
    assert pq4m["chat_template_kwargs"]["reasoning_effort"] == "high"
    assert "enable_thinking" not in pq4m["chat_template_kwargs"]


def test_colab_jupyter_transport_cancels_on_client_disconnect_and_unblocks_next_request(
    tmp_path: Path,
) -> None:
    # Real subprocess worker that stalls on /v1/stall and replies immediately on /v1/fast.
    worker_script = tmp_path / "fake_worker.py"
    worker_script.write_text(
        "import base64, json, sys, time\n"
        "while True:\n"
        "    line = sys.stdin.readline()\n"
        "    if not line: break\n"
        "    req = json.loads(line)\n"
        "    if req['path'] == '/v1/stall':\n"
        "        time.sleep(30)\n"
        "    b64 = base64.b64encode(b'{\"ok\": true}').decode('ascii')\n"
        "    out = {'ok': True, 'status': 200, 'headers': {}, 'body_b64': b64}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    def spawn_fake(cmd: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        return subprocess.Popen([sys.executable, "-u", str(worker_script)], **kwargs)

    transport = bridge_mod.ColabJupyterTransport(
        session="tenon-q4-bench",
        remote_port=8000,
        colab_python=Path(sys.executable),
        max_rpc_timeout_s=30.0,
        popen_fn=spawn_fake,
    )
    reset_calls = {"n": 0}

    def on_reset() -> None:
        reset_calls["n"] += 1
        transport.reset()

    with bridge_mod.VLLMLoopbackBridgeServer(
        upstream_transport=transport.request,
        listen_host="127.0.0.1",
        listen_port=0,
        request_timeout_s=30.0,
        on_close=transport.close,
        on_reset=on_reset,
    ) as bridge:
        # 1. Start a stalling request and disconnect the client after 0.15s.
        sock = socket.create_connection(("127.0.0.1", bridge.bound_port), timeout=5.0)
        sock.sendall(b"GET /v1/stall HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        time.sleep(0.15)
        sock.close()

        # 2. Next request MUST complete rapidly (<3s), proving lock did NOT stall for 30s!
        t0 = time.monotonic()
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            fast = client.get(f"{bridge.base_url}/v1/fast")
            assert fast.status_code == 200
            assert fast.json() == {"ok": True}
            elapsed = time.monotonic() - t0
            assert elapsed < 3.0
            assert transport.cancelled_requests >= 1

            # 3. POST /bridge/reset interrupts an active stalled RPC in <3s without deadlocking.
            stalled_result: dict[str, Any] = {}

            def run_stalled() -> None:
                with httpx.Client(trust_env=False, timeout=15.0) as stall_client:
                    r = stall_client.get(f"{bridge.base_url}/v1/stall")
                    stalled_result["status"] = r.status_code

            t = threading.Thread(target=run_stalled, daemon=True)
            t.start()
            time.sleep(0.2)

            t_rst = time.monotonic()
            rst = client.post(f"{bridge.base_url}/bridge/reset")
            rst_elapsed = time.monotonic() - t_rst
            assert rst.status_code == 200
            assert rst_elapsed < 3.0
            assert reset_calls["n"] == 1

            t.join(timeout=3.0)
            assert not t.is_alive()
            assert stalled_result.get("status") == 504

            # 4. Subsequent request succeeds cleanly after active-RPC reset.
            fast2 = client.get(f"{bridge.base_url}/v1/fast")
            assert fast2.status_code == 200
            assert fast2.json() == {"ok": True}
