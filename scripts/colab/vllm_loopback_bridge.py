#!/usr/bin/env python3
"""Non-interactive Colab-to-Mac/hub `127.0.0.1` loopback bridge for vLLM.

Exposes a Colab runtime's local `127.0.0.1:<remote_port>` OpenAI-compatible vLLM
server at `http://127.0.0.1:<listen_port>/v1` on the local orchestrator (and
optionally on a remote evaluation host like `hub` via `ssh -N -R 127.0.0.1:...`)
with strict fail-closed security rails:
  - ZERO SSH private keys uploaded to Colab: uses `colab ssh --proxy-mode`
    which transmits ONLY the local public key in `X-Colab-Ssh-Pubkey`.
  - ZERO public ports exposed on Colab, local host, or `hub`: every listen,
    forward, and reverse-forward endpoint is validated to loopback only
    (`127.0.0.1`, `localhost`, `::1`).
  - ZERO rogue VM creation or accidental GPU stop: pre-verifies the target
    Colab session already exists via `colab sessions` and NEVER passes `--rm`.
  - TLS CA reliability: injects `certifi` into `REQUESTS_CA_BUNDLE`,
    `SSL_CERT_FILE`, and `WEBSOCKET_CLIENT_CA_BUNDLE` (required by
    `websocket-client` inside `colab ssh --proxy-mode`).
  - Multi-model & LoRA routing: routes `Base` and named `--enable-lora`
    adapters cleanly on the same vLLM server with optional logical aliases,
    unbuffered SSE streaming (`text/event-stream`), bounded timeouts, and
    clean process teardown.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from tenon.core.time_utils import now_cst_iso

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ACCEPTED_SSH_KEY_PREFIXES = (
    "ssh-ed25519 ",
    "ecdsa-sha2-nistp256 ",
    "ecdsa-sha2-nistp384 ",
    "ecdsa-sha2-nistp521 ",
)
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 8019
DEFAULT_REMOTE_VLLM_PORT = 8000
DEFAULT_REQUEST_TIMEOUT_S = 300.0
DEFAULT_RPC_TIMEOUT_S = 120.0
DEFAULT_CONNECT_TIMEOUT_S = 10.0

ReasoningEffortOption = Literal["off", "low", "medium", "high"]
ModelFamilyOption = Literal["auto", "qwen38", "qwen4"]


class BridgeConfigError(ValueError):
    """Raised when bridge configuration violates loopback or isolation guards."""


def validate_loopback_host(host: str, *, label: str = "host") -> str:
    """Strictly require a loopback bind/target host (rejects 0.0.0.0 and external IPs)."""
    cleaned = (host or "").strip().lower()
    if cleaned not in LOOPBACK_HOSTS:
        raise BridgeConfigError(
            f"{label} must be loopback ({sorted(LOOPBACK_HOSTS)}), got {host!r}"
        )
    return cleaned


def validate_port(port: int, *, label: str = "port", allow_zero: bool = False) -> int:
    min_port = 0 if allow_zero else 1
    if not isinstance(port, int) or isinstance(port, bool) or not (min_port <= port <= 65535):
        raise BridgeConfigError(f"{label} must be an integer in [{min_port}, 65535], got {port!r}")
    return port


def validate_loopback_url(url: str, *, label: str = "upstream_url") -> str:
    """Validate that an upstream HTTP URL points strictly to a loopback interface."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise BridgeConfigError(f"{label} must use http/https, got {parsed.scheme!r}")
    validate_loopback_host(parsed.hostname or "", label=f"{label} host")
    if parsed.port is not None:
        validate_port(parsed.port, label=f"{label} port")
    return cleaned.rstrip("/")


def validate_colab_cli_isolation(*, colab_bin: str, colab_config: str | None = None) -> None:
    """Prevent accidental use of secondary isolated Colab CLI entrypoints/configs."""
    bin_name = Path(colab_bin).name.lower()
    if "colab-alt" in bin_name or "colab_alt" in bin_name:
        raise BridgeConfigError(
            f"Refusing to invoke isolated secondary CLI {colab_bin!r}; use primary `colab`."
        )
    if colab_config and "sessions-alt" in Path(colab_config).name.lower():
        raise BridgeConfigError(
            f"Refusing to touch isolated secondary session store {colab_config!r}."
        )


def parse_model_aliases(items: Sequence[str]) -> dict[str, str]:
    """Parse `alias=target_model` CLI mappings for multi-model/LoRA routing."""
    aliases: dict[str, str] = {}
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise BridgeConfigError(f"Invalid --model-alias {raw!r}; expected ALIAS=TARGET_MODEL")
        alias, target = item.split("=", 1)
        alias = alias.strip()
        target = target.strip()
        if not alias or not target:
            raise BridgeConfigError(f"Empty alias or target in --model-alias {raw!r}")
        aliases[alias] = target
    return aliases


def resolve_certifi_bundle(*, colab_bin: str = "colab") -> str | None:
    """Resolve certifi CA bundle from the colab CLI interpreter or current Python."""
    resolved_bin = shutil.which(colab_bin) or colab_bin
    try:
        bin_path = Path(resolved_bin).resolve()
        candidate_py = bin_path.parent / "python"
        if candidate_py.exists() and candidate_py.is_file():
            proc = subprocess.run(
                [str(candidate_py), "-c", "import certifi; print(certifi.where())"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            ca = proc.stdout.strip()
            if proc.returncode == 0 and ca and Path(ca).is_file():
                return ca
    except OSError:
        pass

    try:
        import certifi

        ca = certifi.where()
        if ca and Path(ca).is_file():
            return ca
    except Exception:
        pass
    return None


def build_colab_tls_env(
    ca_bundle: str | None, base_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return environment setting all HTTP and WebSocket TLS CA bundle variables."""
    env = dict(os.environ if base_env is None else base_env)
    if ca_bundle:
        env["REQUESTS_CA_BUNDLE"] = ca_bundle
        env["SSL_CERT_FILE"] = ca_bundle
        # websocket-client inside `colab ssh --proxy-mode` reads WEBSOCKET_CLIENT_CA_BUNDLE.
        env["WEBSOCKET_CLIENT_CA_BUNDLE"] = ca_bundle
    return env


def validate_ssh_pubkey_path(identity: str | None = None) -> tuple[Path, Path | None]:
    """Locate an Ed25519/ECDSA public key and optional private key (rejects ssh-rsa)."""
    if identity:
        expanded = Path(os.path.expanduser(identity))
        if expanded.suffix == ".pub":
            pub_path = expanded
            priv_candidate = expanded.with_suffix("")
            priv_path = priv_candidate if priv_candidate.is_file() else None
        else:
            priv_path = expanded if expanded.is_file() else None
            pub_path = expanded.with_suffix(".pub")
        if not pub_path.is_file():
            raise BridgeConfigError(f"SSH public key not found: {pub_path}")
        key_text = pub_path.read_text(encoding="utf-8").strip()
        if not key_text.startswith(ACCEPTED_SSH_KEY_PREFIXES):
            raise BridgeConfigError(
                f"Colab SSH rejects RSA keys; {pub_path.name} must be Ed25519 or ECDSA."
            )
        return pub_path, priv_path

    ssh_dir = Path(os.path.expanduser("~/.ssh"))
    for name in ("id_ed25519.pub", "id_ecdsa.pub"):
        candidate = ssh_dir / name
        if candidate.is_file():
            key_text = candidate.read_text(encoding="utf-8").strip()
            if key_text.startswith(ACCEPTED_SSH_KEY_PREFIXES):
                priv_candidate = candidate.with_suffix("")
                return candidate, (priv_candidate if priv_candidate.is_file() else None)
    raise BridgeConfigError(
        "No Ed25519/ECDSA public key found in ~/.ssh/ (generate with `ssh-keygen -t ed25519`)."
    )


def verify_colab_session_exists(
    *,
    session: str,
    colab_bin: str = "colab",
    colab_config: str | None = None,
    ca_bundle: str | None = None,
    runner: Any | None = None,
) -> None:
    """Fail closed if the named Colab session does not already exist.

    `colab ssh --proxy-mode -s <name>` auto-creates a new VM when <name> is absent;
    pre-checking `colab sessions` ensures this bridge never allocates rogue GPUs.
    """
    validate_colab_cli_isolation(colab_bin=colab_bin, colab_config=colab_config)
    cleaned = session.strip()
    if not cleaned or not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned):
        raise BridgeConfigError(f"Invalid Colab session name: {session!r}")

    cmd = [colab_bin]
    if colab_config:
        cmd.extend(["--config", colab_config])
    cmd.append("sessions")

    run_fn = runner or subprocess.run
    proc = run_fn(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=build_colab_tls_env(ca_bundle),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`colab sessions` failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    # Match session name as a standalone table/bracketed token (colab-cli >=0.8 prints `[name] ...`)
    # so prefixes cannot collide.
    token_re = re.compile(rf"(?:^|[\s│|\[]){re.escape(cleaned)}(?:$|[\s│|\]])", re.MULTILINE)
    if not token_re.search(proc.stdout or ""):
        raise BridgeConfigError(
            f"Colab session {cleaned!r} not found in `colab sessions`. "
            "Refusing to launch ProxyCommand (would auto-create a new runtime)."
        )


def build_colab_proxy_command(
    *,
    session: str,
    colab_bin: str = "colab",
    colab_config: str | None = None,
    ca_bundle: str | None = None,
    identity_pub: Path | None = None,
) -> str:
    """Build non-interactive OpenSSH ProxyCommand using `colab ssh --proxy-mode` (no `--rm`)."""
    validate_colab_cli_isolation(colab_bin=colab_bin, colab_config=colab_config)
    parts: list[str] = []
    if ca_bundle:
        parts.extend(
            [
                "env",
                f"REQUESTS_CA_BUNDLE={ca_bundle}",
                f"SSL_CERT_FILE={ca_bundle}",
                f"WEBSOCKET_CLIENT_CA_BUNDLE={ca_bundle}",
            ]
        )
    parts.append(colab_bin)
    if colab_config:
        parts.extend(["--config", colab_config])
    # Never pass `--rm`: closing the tunnel must keep the persistent Colab GPU warm.
    parts.extend(["ssh", "--proxy-mode", "-s", session])
    if identity_pub is not None:
        parts.extend(["-i", str(identity_pub)])
    return shlex.join(parts)


def build_colab_tunnel_cmd(
    *,
    session: str,
    local_port: int,
    remote_port: int = DEFAULT_REMOTE_VLLM_PORT,
    local_host: str = DEFAULT_LISTEN_HOST,
    colab_bin: str = "colab",
    colab_config: str | None = None,
    ca_bundle: str | None = None,
    identity_pub: Path | None = None,
    identity_priv: Path | None = None,
) -> list[str]:
    """Build non-interactive `ssh -N -L` loopback tunnel command to a Colab runtime."""
    bind_host = validate_loopback_host(local_host, label="local_host")
    validate_port(local_port, label="local_port")
    validate_port(remote_port, label="remote_port")
    proxy_cmd = build_colab_proxy_command(
        session=session,
        colab_bin=colab_bin,
        colab_config=colab_config,
        ca_bundle=ca_bundle,
        identity_pub=identity_pub,
    )
    cmd = [
        "ssh",
        "-N",
        "-T",
        "-L",
        f"{bind_host}:{local_port}:127.0.0.1:{remote_port}",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={os.devnull}",
        "-o",
        "LogLevel=ERROR",
        "-o",
        f"ProxyCommand={proxy_cmd}",
    ]
    if identity_priv is not None:
        cmd.extend(["-i", str(identity_priv)])
    cmd.append("root@colab-runtime")
    return cmd


def build_hub_reverse_tunnel_cmd(
    *,
    hub_ssh_host: str,
    hub_port: int,
    local_port: int,
    local_host: str = DEFAULT_LISTEN_HOST,
) -> list[str]:
    """Build loopback-only `ssh -N -R` exposing local bridge on `hub`'s `127.0.0.1`."""
    host = (hub_ssh_host or "").strip()
    if not host or any(ch.isspace() for ch in host):
        raise BridgeConfigError(f"Invalid hub SSH host alias: {hub_ssh_host!r}")
    validate_loopback_host(local_host, label="local_host")
    validate_port(hub_port, label="hub_port")
    validate_port(local_port, label="local_port")
    return [
        "ssh",
        "-N",
        "-T",
        "-R",
        f"127.0.0.1:{hub_port}:{local_host}:{local_port}",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ConnectTimeout=15",
        host,
    ]


def find_free_loopback_port(host: str = DEFAULT_LISTEN_HOST) -> int:
    bind_host = validate_loopback_host(host, label="host")
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def wait_for_tcp_loopback(
    host: str,
    port: int,
    *,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.15,
    proc: subprocess.Popen[str] | None = None,
) -> bool:
    """Wait until `host:port` accepts TCP connections (or subprocess exits early)."""
    validate_loopback_host(host, label="host")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(poll_interval_s)
    return False


class SupervisedProcess:
    """Supervises a non-interactive SSH tunnel process with auto-reconnect and clean teardown."""

    def __init__(
        self,
        *,
        name: str,
        cmd: list[str],
        env: Mapping[str, str] | None = None,
        auto_reconnect: bool = True,
        max_backoff_s: float = 30.0,
        popen_fn: Any | None = None,
    ) -> None:
        self.name = name
        self.cmd = list(cmd)
        self.env = dict(env) if env is not None else None
        self.auto_reconnect = auto_reconnect
        self.max_backoff_s = max_backoff_s
        self._popen_fn = popen_fn or subprocess.Popen
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self.restarts = 0
        self.last_exit_code: int | None = None

    def _spawn(self) -> subprocess.Popen[str]:
        # Discard child stdout/stderr so long-running SSH tunnels never deadlock on full pipes.
        return self._popen_fn(
            self.cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            env=self.env,
            start_new_session=True,
        )

    def start(self) -> subprocess.Popen[str]:
        with self._lock:
            self._stop_event.clear()
            self._proc = self._spawn()
            proc = self._proc
        if self.auto_reconnect:
            self._thread = threading.Thread(
                target=self._watch_loop, name=f"watch-{self.name}", daemon=True
            )
            self._thread.start()
        return proc

    def _watch_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            with self._lock:
                proc = self._proc
            if proc is None:
                break
            rc = proc.poll()
            if rc is None:
                self._stop_event.wait(0.5)
                continue
            self.last_exit_code = rc
            if self._stop_event.is_set():
                break
            self._stop_event.wait(backoff)
            if self._stop_event.is_set():
                break
            with self._lock:
                if self._stop_event.is_set():
                    break
                self._proc = self._spawn()
                self.restarts += 1
            backoff = min(self.max_backoff_s, backoff * 2.0)

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def stop(self, *, grace_s: float = 5.0) -> None:
        self._stop_event.set()
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=grace_s)
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


@dataclass
class BridgeMetrics:
    requests_total: int = 0
    stream_requests_total: int = 0
    errors_total: int = 0
    active_streams: int = 0


@dataclass(frozen=True)
class UpstreamResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes


UpstreamTransportFn = Callable[
    ...,
    UpstreamResponse,
]


def resolve_colab_python(colab_bin: str = "colab") -> Path:
    """Locate the Python interpreter inside the primary `google-colab-cli` venv."""
    validate_colab_cli_isolation(colab_bin=colab_bin)
    resolved_bin = shutil.which(colab_bin) or colab_bin
    candidate = Path(resolved_bin).resolve().parent / "python"
    if not candidate.is_file():
        raise BridgeConfigError(
            f"Could not locate google-colab-cli Python next to {resolved_bin!r}"
        )
    return candidate


def strip_stream_for_rpc(body: bytes, *, content_type: str) -> bytes:
    """Force `stream=false` when proxying OpenAI JSON requests over non-streaming RPC."""
    if not body or "json" not in content_type.lower():
        return body
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    if not isinstance(payload, dict) or not payload.get("stream"):
        return body
    payload["stream"] = False
    payload.pop("stream_options", None)
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def chat_completion_json_to_sse_chunks(body: bytes) -> list[bytes]:
    """Convert an OpenAI Chat Completion JSON body into valid OpenAI SSE stream frames."""
    payload = json.loads(body.decode("utf-8"))
    cid = str(payload.get("id") or "chatcmpl-bridge")
    created = int(payload.get("created") or int(time.time()))
    model = str(payload.get("model") or "")
    choices = payload.get("choices") or []

    chunks: list[bytes] = []
    if choices:
        choice = choices[0]
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason") or "stop"

        delta: dict[str, Any] = {"role": str(msg.get("role") or "assistant")}
        reasoning = msg.get("reasoning_content")
        if reasoning is None:
            reasoning = msg.get("reasoning")
        if reasoning:
            delta["reasoning_content"] = reasoning
        if msg.get("content") is not None:
            delta["content"] = msg["content"]
        if msg.get("tool_calls"):
            indexed_tcs = []
            for idx, tc in enumerate(msg["tool_calls"]):
                fn = tc.get("function") or {}
                indexed_tcs.append(
                    {
                        "index": idx,
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": str(tc.get("type") or "function"),
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": (
                                fn.get("arguments")
                                if isinstance(fn.get("arguments"), str)
                                else json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                            ),
                        },
                    }
                )
            delta["tool_calls"] = indexed_tcs

        first_frame = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        chunks.append(f"data: {json.dumps(first_frame, ensure_ascii=False)}\n\n".encode())

        final_frame: dict[str, Any] = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        if payload.get("usage"):
            final_frame["usage"] = payload["usage"]
        chunks.append(f"data: {json.dumps(final_frame, ensure_ascii=False)}\n\n".encode())

    chunks.append(b"data: [DONE]\n\n")
    return chunks


# Executed inside google-colab-cli's Python venv so `colab_cli.runtime.ColabRuntime`
# stays persistent over one authenticated WSS session without uploading any SSH keys.
_COLAB_JUPYTER_WORKER_SCRIPT = r"""
import base64, json, os, signal, sys, urllib.error, urllib.request
import requests

from colab_cli.common import State
from colab_cli.runtime import ColabRuntime

SENTINEL_START = "__TENON_RPC_START__"
SENTINEL_END = "__TENON_RPC_END__"

session_name = sys.argv[1]
remote_port = int(sys.argv[2])
config_path = sys.argv[3] or None

st = State()
if config_path:
    st.config_path = config_path

_cur_session = None
rt = None


def _interrupt_kernel():
    try:
        s = _cur_session or st.get_session(session_name, ignore_missing_session=True)
        kid = getattr(rt, "kernel_id", None) or (s.kernel_id if s else None)
        if s and kid:
            requests.post(
                f"{s.url.rstrip('/')}/api/kernels/{kid}/interrupt",
                headers={
                    "X-Colab-Runtime-Proxy-Token": s.token,
                    "X-Colab-Client-Agent": "colab-cli",
                },
                timeout=3,
            )
    except Exception:
        pass


def _on_term(*_):
    _interrupt_kernel()
    os._exit(0)


signal.signal(signal.SIGTERM, _on_term)
signal.signal(signal.SIGINT, _on_term)


def _connect():
    global _cur_session
    s = st.get_session(session_name, ignore_missing_session=True)
    if s is None:
        raise RuntimeError(f"Colab session {session_name!r} not found")
    _cur_session = s
    return ColabRuntime(url=s.url, token=s.token, session_name=session_name, kernel_id=s.kernel_id)


rt = _connect()


def _exec_rpc(req):
    global rt
    path = str(req.get("path") or "/")
    if not path.startswith("/"):
        raise ValueError(f"Invalid RPC path: {path!r}")
    method = str(req.get("method") or "GET").upper()
    headers = req.get("headers") or {}
    body_b64 = str(req.get("body_b64") or "")
    timeout_s = float(req.get("timeout_s") or 120.0)
    payload_json = json.dumps(
        {
            "method": method,
            "url": f"http://127.0.0.1:{remote_port}{path}",
            "headers": headers,
            "body_b64": body_b64,
            "timeout_s": timeout_s,
        }
    )
    remote_code = (
        "import base64, json, urllib.error, urllib.request\n"
        f"_p = json.loads({payload_json!r})\n"
        "_raw = base64.b64decode(_p['body_b64']) if _p['body_b64'] else None\n"
        "_req = urllib.request.Request(\n"
        "  _p['url'], data=_raw, headers=_p['headers'], method=_p['method']\n"
        ")\n"
        "try:\n"
        "  with urllib.request.urlopen(_req, timeout=_p['timeout_s']) as _r:\n"
        "    _b64 = base64.b64encode(_r.read()).decode('ascii')\n"
        "    _out = {\n"
        "      'ok': True, 'status': _r.status,\n"
        "      'headers': dict(_r.headers.items()), 'body_b64': _b64,\n"
        "    }\n"
        "except urllib.error.HTTPError as _e:\n"
        "  _b64 = base64.b64encode(_e.read() or b'').decode('ascii')\n"
        "  _hdrs = dict(_e.headers.items()) if _e.headers else {}\n"
        "  _out = {'ok': True, 'status': int(_e.code), 'headers': _hdrs, 'body_b64': _b64}\n"
        "except TimeoutError as _e:\n"
        "  _out = {'ok': False, 'error_type': 'timeout', 'message': str(_e)}\n"
        "except Exception as _e:\n"
        "  _msg = f'{type(_e).__name__}: {_e}'\n"
        "  _out = {'ok': False, 'error_type': 'upstream', 'message': _msg}\n"
        f"print({SENTINEL_START!r} + json.dumps(_out) + {SENTINEL_END!r}, flush=True)\n"
    )
    for attempt in range(2):
        try:
            outs = rt.execute_code(remote_code, timeout=timeout_s + 10.0)
            txt = "".join(o.get("text", "") for o in outs if o.get("output_type") == "stream")
            if SENTINEL_START in txt and SENTINEL_END in txt:
                chunk = txt.split(SENTINEL_START, 1)[1].split(SENTINEL_END, 1)[0]
                return json.loads(chunk)
            raise RuntimeError(f"Missing RPC sentinel in kernel output: {txt[:300]}")
        except TimeoutError as exc:
            _interrupt_kernel()
            return {"ok": False, "error_type": "timeout", "message": str(exc)}
        except Exception as exc:
            if attempt == 0:
                rt = _connect()
                continue
            err_msg = f"{type(exc).__name__}: {exc}"
            return {"ok": False, "error_type": "upstream", "message": err_msg}


# Use readline() instead of `for line in sys.stdin` to avoid TextIOWrapper read-ahead buffering.
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line:
        continue
    try:
        resp = _exec_rpc(json.loads(line))
    except Exception as exc:
        resp = {"ok": False, "error_type": "upstream", "message": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()

os._exit(0)
"""


def _is_client_disconnected(sock: socket.socket | None) -> bool:
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        peek = sock.recv(1, socket.MSG_PEEK)
        return peek == b""
    except OSError:
        return True


class ColabJupyterTransport:
    """Routes local HTTP requests to Colab's `127.0.0.1:<remote_port>` via Colab Jupyter WSS."""

    def __init__(
        self,
        *,
        session: str,
        remote_port: int = DEFAULT_REMOTE_VLLM_PORT,
        colab_bin: str = "colab",
        colab_config: str | None = None,
        ca_bundle: str | None = None,
        colab_python: Path | None = None,
        max_rpc_timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        popen_fn: Any | None = None,
    ) -> None:
        validate_colab_cli_isolation(colab_bin=colab_bin, colab_config=colab_config)
        validate_port(remote_port, label="remote_port")
        self.session = session
        self.remote_port = remote_port
        self.colab_bin = colab_bin
        self.colab_config = colab_config
        self.ca_bundle = ca_bundle
        self.colab_python = colab_python or resolve_colab_python(colab_bin)
        self.max_rpc_timeout_s = max(5.0, float(max_rpc_timeout_s))
        self._popen_fn = popen_fn or subprocess.Popen
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self.cancelled_requests = 0

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            cmd = [
                str(self.colab_python),
                "-u",
                "-c",
                _COLAB_JUPYTER_WORKER_SCRIPT,
                self.session,
                str(self.remote_port),
                self.colab_config or "",
            ]
            self._proc = self._popen_fn(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env=build_colab_tls_env(self.ca_bundle),
                start_new_session=True,
            )
        return self._proc

    def _readline_with_cancel(
        self,
        proc: subprocess.Popen[str],
        *,
        deadline_s: float,
        client_sock: socket.socket | None = None,
    ) -> str:
        assert proc.stdout is not None
        deadline = time.monotonic() + deadline_s
        while True:
            if self._cancel_event.is_set():
                self.cancelled_requests += 1
                self._terminate_locked()
                raise httpx.ReadTimeout("Colab Jupyter RPC cancelled by bridge reset.")
            if _is_client_disconnected(client_sock):
                self.cancelled_requests += 1
                # SIGTERM triggers the worker's remote kernel interrupt before exiting,
                # preventing abandoned slow turns from stalling the next CVE.
                self._terminate_locked()
                raise httpx.ReadTimeout("Local client disconnected; cancelled remote Colab RPC.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.cancelled_requests += 1
                self._terminate_locked()
                raise httpx.ReadTimeout(
                    f"Colab Jupyter RPC exceeded bounded deadline ({deadline_s:.1f}s)."
                )
            wait_slice = min(0.2, remaining)
            try:
                ready, _, _ = select.select([proc.stdout], [], [], wait_slice)
            except (OSError, ValueError):
                # Fallback for mocked non-fd stdout streams in unit tests.
                return proc.stdout.readline()
            if ready:
                return proc.stdout.readline()

    def request(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        body: bytes,
        timeout_s: float,
        *,
        client_sock: socket.socket | None = None,
    ) -> UpstreamResponse:
        if not path.startswith("/"):
            raise BridgeConfigError(f"Upstream path must start with '/': {path!r}")
        effective_timeout = max(1.0, min(float(timeout_s), self.max_rpc_timeout_s))
        req_line = json.dumps(
            {
                "method": method,
                "path": path,
                "headers": headers,
                "body_b64": base64.b64encode(body).decode("ascii") if body else "",
                "timeout_s": effective_timeout,
            }
        )
        with self._lock:
            proc = self._ensure_worker()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(req_line + "\n")
                proc.stdin.flush()
                raw_reply = self._readline_with_cancel(
                    proc,
                    deadline_s=effective_timeout + 15.0,
                    client_sock=client_sock,
                )
            except httpx.TimeoutException:
                raise
            except OSError as exc:
                self._terminate_locked()
                raise httpx.ConnectError(f"Colab Jupyter worker I/O error: {exc}") from exc

            if not raw_reply:
                self._terminate_locked()
                raise httpx.ConnectError("Colab Jupyter worker exited unexpectedly.")

        reply = json.loads(raw_reply)
        if not reply.get("ok"):
            msg = str(reply.get("message") or "Colab Jupyter RPC failed")
            if reply.get("error_type") == "timeout":
                raise httpx.ReadTimeout(msg)
            raise httpx.ConnectError(msg)

        resp_body = base64.b64decode(reply["body_b64"]) if reply.get("body_b64") else b""
        resp_headers = {str(k): str(v) for k, v in (reply.get("headers") or {}).items()}
        return UpstreamResponse(
            status_code=int(reply["status"]),
            headers=resp_headers,
            body=resp_body,
        )

    def reset(self) -> None:
        """Cancel any active RPC by signaling the waiter and terminating the worker."""
        # Signal before acquiring _lock so an in-flight _readline_with_cancel() aborts
        # immediately rather than deadlocking reset() until the stalled RPC times out.
        self._cancel_event.set()
        with self._lock:
            try:
                self._terminate_locked()
            finally:
                self._cancel_event.clear()

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4.0)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except OSError:
                    pass

    def close(self) -> None:
        self._cancel_event.set()
        with self._lock:
            try:
                self._terminate_locked()
            finally:
                self._cancel_event.clear()


def _resolve_model_family(
    *,
    configured_family: ModelFamilyOption,
    resolved_model: str | None,
) -> Literal["qwen38", "qwen4"]:
    if configured_family in {"qwen38", "qwen4"}:
        return configured_family
    lower = (resolved_model or "").lower()
    if any(tok in lower for tok in ("qwen4", "exp2c", "spec_ps")):
        return "qwen4"
    return "qwen38"


def _normalize_reasoning_effort(raw: Any) -> ReasoningEffortOption | None:
    if not isinstance(raw, str):
        return None
    tok = raw.strip().lower()
    if tok in {"off", "none", "disabled"}:
        return "off"
    if tok in {"minimal", "low"}:
        return "low"
    if tok == "medium":
        return "medium"
    if tok in {"high", "xhigh", "max"}:
        return "high"
    return None


def rewrite_request_model_payload(
    body: bytes,
    *,
    content_type: str,
    model_aliases: Mapping[str, str],
    default_reasoning_effort: ReasoningEffortOption | None = None,
    default_max_tokens: int | None = None,
    model_family: ModelFamilyOption = "auto",
) -> tuple[bytes, bool, str | None]:
    """Apply model aliases plus symmetric reasoning-effort and max_tokens controls."""
    if not body or "json" not in content_type.lower():
        return body, False, None
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body, False, None
    if not isinstance(payload, dict):
        return body, False, None

    mutated = False
    is_stream = bool(payload.get("stream"))
    requested_model = payload.get("model")
    resolved_model = str(requested_model) if isinstance(requested_model, str) else None
    if resolved_model and resolved_model in model_aliases:
        resolved_model = model_aliases[resolved_model]
        payload["model"] = resolved_model
        mutated = True

    is_chat_req = isinstance(payload.get("messages"), list)
    if is_chat_req:
        if default_max_tokens is not None and default_max_tokens > 0:
            cap = int(default_max_tokens)
            for key in ("max_tokens", "max_completion_tokens"):
                if key in payload and isinstance(payload[key], int):
                    if payload[key] > cap:
                        payload[key] = cap
                        mutated = True
            if "max_tokens" not in payload and "max_completion_tokens" not in payload:
                payload["max_tokens"] = cap
                mutated = True

        req_effort = _normalize_reasoning_effort(payload.get("reasoning_effort"))
        effective_effort = req_effort if req_effort is not None else default_reasoning_effort
        if effective_effort is not None:
            family = _resolve_model_family(
                configured_family=model_family,
                resolved_model=resolved_model,
            )
            raw_ctk = payload.get("chat_template_kwargs")
            ctk: dict[str, Any] = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
            if effective_effort == "off":
                # Qwen4 forbids conflicting enable_thinking + reasoning_effort; use
                # top-level reasoning_effort='none'. Qwen3.8 uses enable_thinking=False.
                ctk.pop("reasoning_effort", None)
                if family == "qwen4":
                    ctk.pop("enable_thinking", None)
                    payload["reasoning_effort"] = "none"
                    if ctk:
                        payload["chat_template_kwargs"] = ctk
                    else:
                        payload.pop("chat_template_kwargs", None)
                else:
                    payload.pop("reasoning_effort", None)
                    ctk["enable_thinking"] = False
                    payload["chat_template_kwargs"] = ctk
                mutated = True
            else:
                if family == "qwen4":
                    # Qwen4 encoding_qwen4.py accepts ('low', 'high', 'xhigh'), never 'medium'.
                    mapped = "low" if effective_effort == "low" else "high"
                    ctk.pop("enable_thinking", None)
                    ctk["reasoning_effort"] = mapped
                    ctk["preserve_thinking"] = True
                    payload["reasoning_effort"] = mapped
                    payload["chat_template_kwargs"] = ctk
                else:
                    mapped = "xhigh" if effective_effort == "high" else effective_effort
                    ctk["enable_thinking"] = True
                    ctk["reasoning_effort"] = mapped
                    ctk["preserve_thinking"] = True
                    payload["reasoning_effort"] = mapped
                    payload["chat_template_kwargs"] = ctk
                mutated = True

    if mutated:
        return json.dumps(payload, ensure_ascii=False).encode("utf-8"), is_stream, resolved_model
    return body, is_stream, resolved_model


def inject_model_aliases_into_models_response(
    body: bytes,
    *,
    model_aliases: Mapping[str, str],
) -> bytes:
    """Expose configured logical aliases alongside upstream vLLM `/v1/models` entries."""
    if not model_aliases or not body:
        return body
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return body

    existing_ids = {
        str(item.get("id")) for item in payload["data"] if isinstance(item, dict) and item.get("id")
    }
    for alias, target in sorted(model_aliases.items()):
        if alias not in existing_ids:
            payload["data"].append(
                {
                    "id": alias,
                    "object": "model",
                    "owned_by": "tenon-bridge-alias",
                    "root": target,
                }
            )
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class VLLMLoopbackBridgeServer:
    """Threaded loopback HTTP reverse proxy for OpenAI-compatible vLLM endpoints."""

    def __init__(
        self,
        *,
        upstream_url: str | None = None,
        upstream_transport: UpstreamTransportFn | None = None,
        upstream_label: str | None = None,
        listen_host: str = DEFAULT_LISTEN_HOST,
        listen_port: int = DEFAULT_LISTEN_PORT,
        model_aliases: Mapping[str, str] | None = None,
        default_reasoning_effort: ReasoningEffortOption | None = None,
        default_max_tokens: int | None = None,
        model_family: ModelFamilyOption = "auto",
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        tunnels: Sequence[SupervisedProcess] = (),
        on_close: Callable[[], None] | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> None:
        if upstream_url is None and upstream_transport is None:
            raise BridgeConfigError(
                "VLLMLoopbackBridgeServer requires `upstream_url` or `upstream_transport`."
            )
        if default_max_tokens is not None and default_max_tokens < 1:
            raise BridgeConfigError(
                f"default_max_tokens must be >= 1, got {default_max_tokens!r}"
            )
        self.upstream_url = (
            validate_loopback_url(upstream_url, label="upstream_url")
            if upstream_url is not None
            else (upstream_label or "colab-jupyter://127.0.0.1:8000")
        )
        self._upstream_transport = upstream_transport
        self._on_close = on_close
        self._on_reset = on_reset
        self.listen_host = validate_loopback_host(listen_host, label="listen_host")
        self.listen_port = validate_port(listen_port, label="listen_port", allow_zero=True)
        self.model_aliases = dict(model_aliases or {})
        self.default_reasoning_effort = default_reasoning_effort
        self.default_max_tokens = default_max_tokens
        self.model_family = model_family
        self.request_timeout_s = request_timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.tunnels = list(tunnels)
        self.metrics = BridgeMetrics()
        self._metrics_lock = threading.Lock()
        # trust_env=False guarantees loopback bridge traffic never touches host HTTP/SOCKS proxies.
        self._client: httpx.Client | None = (
            httpx.Client(
                base_url=self.upstream_url,
                trust_env=False,
                timeout=httpx.Timeout(
                    connect=self.connect_timeout_s,
                    read=self.request_timeout_s,
                    write=self.request_timeout_s,
                    pool=self.connect_timeout_s,
                ),
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
            )
            if upstream_transport is None
            else None
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._server is None:
            return self.listen_port
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        host = f"[{self.listen_host}]" if ":" in self.listen_host else self.listen_host
        return f"http://{host}:{self.bound_port}"

    def _build_handler_cls(self) -> type[BaseHTTPRequestHandler]:
        bridge = self

        class _ProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def _handle_bridge_health(self) -> None:
                upstream_ok = False
                upstream_models: list[str] = []
                upstream_error: str | None = None
                try:
                    if bridge._upstream_transport is not None:
                        up = bridge._upstream_transport("GET", "/v1/models", {}, b"", 15.0)
                        status_code = up.status_code
                        data = json.loads(up.body.decode("utf-8")) if status_code == 200 else {}
                    else:
                        assert bridge._client is not None
                        resp = bridge._client.get("/v1/models", timeout=5.0)
                        status_code = resp.status_code
                        data = resp.json() if status_code == 200 else {}
                    if status_code == 200:
                        upstream_ok = True
                        if isinstance(data, dict) and isinstance(data.get("data"), list):
                            upstream_models = [
                                str(item.get("id"))
                                for item in data["data"]
                                if isinstance(item, dict) and item.get("id")
                            ]
                    else:
                        upstream_error = f"HTTP {status_code}"
                except Exception as exc:
                    upstream_error = f"{type(exc).__name__}: {exc}"

                with bridge._metrics_lock:
                    snap = {
                        "requests_total": bridge.metrics.requests_total,
                        "stream_requests_total": bridge.metrics.stream_requests_total,
                        "errors_total": bridge.metrics.errors_total,
                        "active_streams": bridge.metrics.active_streams,
                    }

                self._send_json(
                    200 if upstream_ok else 503,
                    {
                        "status": "ok" if upstream_ok else "degraded",
                        "listen_url": f"{bridge.base_url}/v1",
                        "upstream_url": bridge.upstream_url,
                        "upstream_healthy": upstream_ok,
                        "upstream_models": upstream_models,
                        "upstream_error": upstream_error,
                        "model_aliases": bridge.model_aliases,
                        "default_reasoning_effort": bridge.default_reasoning_effort,
                        "default_max_tokens": bridge.default_max_tokens,
                        "model_family": bridge.model_family,
                        "tunnels": [
                            {
                                "name": t.name,
                                "running": t.is_running(),
                                "restarts": t.restarts,
                            }
                            for t in bridge.tunnels
                        ],
                        "metrics": snap,
                        "timestamp_cst": now_cst_iso(),
                    },
                )

            def _forward(self, method: str) -> None:
                if method == "GET" and self.path == "/bridge/health":
                    self._handle_bridge_health()
                    return
                if method == "POST" and self.path == "/bridge/reset":
                    if bridge._on_reset is not None:
                        bridge._on_reset()
                    self._send_json(200, {"status": "reset", "timestamp_cst": now_cst_iso()})
                    return

                content_length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(content_length) if content_length > 0 else b""
                content_type = self.headers.get("Content-Type", "")
                fwd_body, is_stream, _ = rewrite_request_model_payload(
                    raw_body,
                    content_type=content_type,
                    model_aliases=bridge.model_aliases,
                    default_reasoning_effort=bridge.default_reasoning_effort,
                    default_max_tokens=bridge.default_max_tokens,
                    model_family=bridge.model_family,
                )

                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in HOP_BY_HOP_HEADERS
                }
                with bridge._metrics_lock:
                    bridge.metrics.requests_total += 1
                    if is_stream:
                        bridge.metrics.stream_requests_total += 1

                try:
                    if bridge._upstream_transport is not None:
                        rpc_body = (
                            strip_stream_for_rpc(fwd_body, content_type=content_type)
                            if is_stream
                            else fwd_body
                        )
                        if is_stream:
                            with bridge._metrics_lock:
                                bridge.metrics.active_streams += 1
                        try:
                            try:
                                up = bridge._upstream_transport(
                                    method,
                                    self.path,
                                    fwd_headers,
                                    rpc_body,
                                    bridge.request_timeout_s,
                                    client_sock=self.connection,
                                )
                            except TypeError:
                                up = bridge._upstream_transport(
                                    method,
                                    self.path,
                                    fwd_headers,
                                    rpc_body,
                                    bridge.request_timeout_s,
                                )
                            if is_stream and up.status_code == 200:
                                sse_chunks = chat_completion_json_to_sse_chunks(up.body)
                                self.send_response(200)
                                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                                self.send_header("Cache-Control", "no-cache")
                                self.send_header("Connection", "close")
                                self.end_headers()
                                for ch in sse_chunks:
                                    self.wfile.write(ch)
                                    self.wfile.flush()
                                return
                            resp_body = up.body
                            if (
                                method == "GET"
                                and self.path.split("?", 1)[0] == "/v1/models"
                                and up.status_code == 200
                            ):
                                resp_body = inject_model_aliases_into_models_response(
                                    resp_body, model_aliases=bridge.model_aliases
                                )
                            self.send_response(up.status_code)
                            for hk, hv in up.headers.items():
                                if hk.lower() not in HOP_BY_HOP_HEADERS:
                                    self.send_header(hk, hv)
                            self.send_header("Content-Length", str(len(resp_body)))
                            self.send_header("Connection", "close")
                            self.end_headers()
                            if resp_body:
                                self.wfile.write(resp_body)
                                self.wfile.flush()
                            return
                        finally:
                            if is_stream:
                                with bridge._metrics_lock:
                                    bridge.metrics.active_streams -= 1

                    assert bridge._client is not None
                    if is_stream:
                        with bridge._metrics_lock:
                            bridge.metrics.active_streams += 1
                        try:
                            with bridge._client.stream(
                                method,
                                self.path,
                                headers=fwd_headers,
                                content=fwd_body if fwd_body else None,
                            ) as up_resp:
                                self.send_response(up_resp.status_code)
                                for hk, hv in up_resp.headers.items():
                                    if hk.lower() not in HOP_BY_HOP_HEADERS:
                                        self.send_header(hk, hv)
                                self.send_header("Cache-Control", "no-cache")
                                self.send_header("Connection", "close")
                                self.end_headers()
                                for chunk in up_resp.iter_raw():
                                    if chunk:
                                        self.wfile.write(chunk)
                                        self.wfile.flush()
                        finally:
                            with bridge._metrics_lock:
                                bridge.metrics.active_streams -= 1
                        return

                    up_resp = bridge._client.request(
                        method,
                        self.path,
                        headers=fwd_headers,
                        content=fwd_body if fwd_body else None,
                    )
                    resp_body = up_resp.content
                    if (
                        method == "GET"
                        and self.path.split("?", 1)[0] == "/v1/models"
                        and up_resp.status_code == 200
                    ):
                        resp_body = inject_model_aliases_into_models_response(
                            resp_body, model_aliases=bridge.model_aliases
                        )

                    self.send_response(up_resp.status_code)
                    for hk, hv in up_resp.headers.items():
                        if hk.lower() not in HOP_BY_HOP_HEADERS:
                            self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if resp_body:
                        self.wfile.write(resp_body)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except httpx.TimeoutException as exc:
                    with bridge._metrics_lock:
                        bridge.metrics.errors_total += 1
                    self._send_json(
                        504,
                        {
                            "error": {
                                "type": "bridge_timeout",
                                "message": f"Upstream vLLM timed out: {exc}",
                            }
                        },
                    )
                except httpx.HTTPError as exc:
                    with bridge._metrics_lock:
                        bridge.metrics.errors_total += 1
                    self._send_json(
                        502,
                        {
                            "error": {
                                "type": "bridge_upstream_error",
                                "message": f"Upstream vLLM unreachable: {exc}",
                            }
                        },
                    )

            def do_GET(self) -> None:  # noqa: N802
                self._forward("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._forward("POST")

            def do_DELETE(self) -> None:  # noqa: N802
                self._forward("DELETE")

        return _ProxyHandler

    def start(self) -> str:
        if self._server is not None:
            return f"{self.base_url}/v1"
        handler_cls = self._build_handler_cls()
        server = ThreadingHTTPServer((self.listen_host, self.listen_port), handler_cls)
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="vllm-loopback-bridge",
            daemon=True,
        )
        self._thread.start()
        return f"{self.base_url}/v1"

    def stop(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._client is not None:
            self._client.close()
        if self._on_close is not None:
            self._on_close()

    def __enter__(self) -> VLLMLoopbackBridgeServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Non-interactive loopback-only OpenAI vLLM bridge for Google Colab "
            "(via `colab ssh --proxy-mode`) with optional `hub` reverse loopback tunnel."
        )
    )
    parser.add_argument(
        "--session",
        "-s",
        type=str,
        default="",
        help="Existing Colab session name running vLLM (mutually exclusive with --upstream-url).",
    )
    parser.add_argument(
        "--transport",
        type=str,
        choices=["colab_jupyter", "ssh"],
        default="colab_jupyter",
        help=(
            "Colab transport when --session is set: `colab_jupyter` (authenticated Jupyter WSS "
            "RPC; works even when /colab/ssh returns 403) or `ssh` (`colab ssh --proxy-mode`)."
        ),
    )
    parser.add_argument(
        "--upstream-url",
        type=str,
        default="",
        help=(
            "Direct loopback upstream URL (e.g. http://127.0.0.1:8000) for local testing "
            "or an already-open tunnel (mutually exclusive with --session)."
        ),
    )
    parser.add_argument(
        "--colab-bin",
        type=str,
        default="colab",
        help="Primary Colab CLI executable (isolated secondary CLIs are rejected).",
    )
    parser.add_argument(
        "--colab-config",
        type=str,
        default=None,
        help="Optional primary Colab CLI sessions.json path.",
    )
    parser.add_argument(
        "--identity",
        "-i",
        type=str,
        default=None,
        help="Optional Ed25519/ECDSA SSH key path (only the .pub key is sent to Colab).",
    )
    parser.add_argument(
        "--remote-port",
        type=int,
        default=DEFAULT_REMOTE_VLLM_PORT,
        help="Loopback vLLM port inside the Colab runtime (default: 8000).",
    )
    parser.add_argument(
        "--tunnel-port",
        type=int,
        default=0,
        help="Intermediate local loopback port for Colab SSH forward (0 = auto free port).",
    )
    parser.add_argument(
        "--listen-host",
        type=str,
        default=DEFAULT_LISTEN_HOST,
        help="Local bridge bind host (loopback only; default: 127.0.0.1).",
    )
    parser.add_argument(
        "--listen-port",
        type=int,
        default=DEFAULT_LISTEN_PORT,
        help="Local bridge listen port (default: 8019).",
    )
    parser.add_argument(
        "--model-alias",
        action="append",
        default=[],
        help="Optional ALIAS=TARGET_MODEL routing entry (repeatable, e.g. tenon=spec_ps).",
    )
    parser.add_argument(
        "--default-reasoning-effort",
        type=str,
        choices=["off", "low", "medium", "high"],
        default=None,
        help=(
            "Optional default reasoning effort injected symmetrically for Base & LoRA on "
            "chat completions (`off` disables thinking; `low`/`medium`/`high` bounds thinking)."
        ),
    )
    parser.add_argument(
        "--default-max-tokens",
        type=int,
        default=None,
        help="Optional per-turn max_tokens cap applied symmetrically to chat completions.",
    )
    parser.add_argument(
        "--model-family",
        type=str,
        choices=["auto", "qwen38", "qwen4"],
        default="auto",
        help="Model family for reasoning_effort/chat_template_kwargs translation (default: auto).",
    )
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_S,
        help="Upstream read/write timeout per inference request in seconds.",
    )
    parser.add_argument(
        "--rpc-timeout-s",
        type=float,
        default=DEFAULT_RPC_TIMEOUT_S,
        help="Hard per-RPC deadline in seconds for `--transport colab_jupyter` (default: 120).",
    )
    parser.add_argument(
        "--expose-to-hub",
        action="store_true",
        help=(
            "Also open a loopback-only reverse tunnel "
            "(`-R 127.0.0.1:<hub-port>:...`) to --hub-host."
        ),
    )
    parser.add_argument(
        "--hub-host",
        type=str,
        default="hub",
        help="SSH host alias for optional --expose-to-hub reverse tunnel (default: hub).",
    )
    parser.add_argument(
        "--hub-port",
        type=int,
        default=DEFAULT_LISTEN_PORT,
        help="Loopback port on --hub-host when --expose-to-hub is set (default: 8019).",
    )
    parser.add_argument(
        "--ready-file",
        type=Path,
        default=None,
        help="Optional JSON path written once the bridge is listening and ready.",
    )
    parser.add_argument(
        "--startup-timeout-s",
        type=float,
        default=30.0,
        help="Seconds to wait for the Colab SSH tunnel to accept connections.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if bool(args.session) == bool(args.upstream_url):
        raise BridgeConfigError("Specify exactly one of `--session` or `--upstream-url`.")

    listen_host = validate_loopback_host(args.listen_host, label="--listen-host")
    validate_port(args.listen_port, label="--listen-port", allow_zero=True)
    model_aliases = parse_model_aliases(args.model_alias)

    tunnels: list[SupervisedProcess] = []
    upstream_url: str | None = None
    upstream_transport: UpstreamTransportFn | None = None
    upstream_label: str | None = None
    on_close: Callable[[], None] | None = None
    on_reset: Callable[[], None] | None = None

    if args.session:
        ca_bundle = resolve_certifi_bundle(colab_bin=args.colab_bin)
        verify_colab_session_exists(
            session=args.session,
            colab_bin=args.colab_bin,
            colab_config=args.colab_config,
            ca_bundle=ca_bundle,
        )
        if args.transport == "colab_jupyter":
            jupyter_transport = ColabJupyterTransport(
                session=args.session,
                remote_port=args.remote_port,
                colab_bin=args.colab_bin,
                colab_config=args.colab_config,
                ca_bundle=ca_bundle,
                max_rpc_timeout_s=args.rpc_timeout_s,
            )
            upstream_transport = jupyter_transport.request
            upstream_label = f"colab-jupyter://{args.session}:127.0.0.1:{args.remote_port}"
            on_close = jupyter_transport.close
            on_reset = jupyter_transport.reset
        else:
            pub_key, priv_key = validate_ssh_pubkey_path(args.identity)
            tunnel_port = args.tunnel_port or find_free_loopback_port(DEFAULT_LISTEN_HOST)
            colab_cmd = build_colab_tunnel_cmd(
                session=args.session,
                local_port=tunnel_port,
                remote_port=args.remote_port,
                local_host=DEFAULT_LISTEN_HOST,
                colab_bin=args.colab_bin,
                colab_config=args.colab_config,
                ca_bundle=ca_bundle,
                identity_pub=pub_key,
                identity_priv=priv_key,
            )
            colab_tunnel = SupervisedProcess(
                name=f"colab-{args.session}",
                cmd=colab_cmd,
                env=build_colab_tls_env(ca_bundle),
                auto_reconnect=True,
            )
            proc = colab_tunnel.start()
            tunnels.append(colab_tunnel)
            if not wait_for_tcp_loopback(
                DEFAULT_LISTEN_HOST, tunnel_port, timeout_s=args.startup_timeout_s, proc=proc
            ):
                colab_tunnel.stop()
                raise RuntimeError(
                    f"Colab SSH tunnel to session {args.session!r} did not become ready on "
                    f"127.0.0.1:{tunnel_port} within {args.startup_timeout_s}s."
                )
            upstream_url = f"http://127.0.0.1:{tunnel_port}"
    else:
        upstream_url = validate_loopback_url(args.upstream_url, label="--upstream-url")

    bridge = VLLMLoopbackBridgeServer(
        upstream_url=upstream_url,
        upstream_transport=upstream_transport,
        upstream_label=upstream_label,
        listen_host=listen_host,
        listen_port=args.listen_port,
        model_aliases=model_aliases,
        default_reasoning_effort=args.default_reasoning_effort,
        default_max_tokens=args.default_max_tokens,
        model_family=args.model_family,
        request_timeout_s=args.request_timeout_s,
        tunnels=tunnels,
        on_close=on_close,
        on_reset=on_reset,
    )

    stop_event = threading.Event()

    def _handle_signal(signum: int, frame: Any) -> None:
        stop_event.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_signal)

    try:
        endpoint = bridge.start()
        if args.expose_to_hub:
            hub_cmd = build_hub_reverse_tunnel_cmd(
                hub_ssh_host=args.hub_host,
                hub_port=args.hub_port,
                local_port=bridge.bound_port,
                local_host=listen_host,
            )
            hub_tunnel = SupervisedProcess(
                name=f"hub-{args.hub_host}",
                cmd=hub_cmd,
                auto_reconnect=True,
            )
            hub_tunnel.start()
            tunnels.append(hub_tunnel)
            bridge.tunnels.append(hub_tunnel)

        ready_payload = {
            "status": "listening",
            "openai_base_url": endpoint,
            "health_url": f"{bridge.base_url}/bridge/health",
            "upstream_url": bridge.upstream_url,
            "transport": args.transport if args.session else "http_proxy",
            "model_aliases": model_aliases,
            "default_reasoning_effort": args.default_reasoning_effort,
            "default_max_tokens": args.default_max_tokens,
            "model_family": args.model_family,
            "hub_reverse_endpoint": (
                f"http://127.0.0.1:{args.hub_port}/v1" if args.expose_to_hub else None
            ),
            "timestamp_cst": now_cst_iso(),
        }
        if args.ready_file is not None:
            args.ready_file.parent.mkdir(parents=True, exist_ok=True)
            args.ready_file.write_text(
                json.dumps(ready_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(ready_payload, ensure_ascii=False), flush=True)
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        bridge.stop()
        for tunnel in reversed(tunnels):
            tunnel.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
