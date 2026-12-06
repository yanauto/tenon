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
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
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
DEFAULT_CONNECT_TIMEOUT_S = 10.0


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
    # Match session name as a standalone whitespace/table token so prefixes cannot collide.
    token_re = re.compile(rf"(?:^|[\s│|]){re.escape(cleaned)}(?:$|[\s│|])", re.MULTILINE)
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


def rewrite_request_model_payload(
    body: bytes,
    *,
    content_type: str,
    model_aliases: Mapping[str, str],
) -> tuple[bytes, bool, str | None]:
    """Apply optional logical model aliases (`Base` vs `Tenon LoRA`) and detect streaming."""
    if not body or "json" not in content_type.lower():
        return body, False, None
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body, False, None
    if not isinstance(payload, dict):
        return body, False, None

    is_stream = bool(payload.get("stream"))
    requested_model = payload.get("model")
    resolved_model = str(requested_model) if isinstance(requested_model, str) else None
    if resolved_model and resolved_model in model_aliases:
        resolved_model = model_aliases[resolved_model]
        payload["model"] = resolved_model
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
        upstream_url: str,
        listen_host: str = DEFAULT_LISTEN_HOST,
        listen_port: int = DEFAULT_LISTEN_PORT,
        model_aliases: Mapping[str, str] | None = None,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        tunnels: Sequence[SupervisedProcess] = (),
    ) -> None:
        self.upstream_url = validate_loopback_url(upstream_url, label="upstream_url")
        self.listen_host = validate_loopback_host(listen_host, label="listen_host")
        self.listen_port = validate_port(listen_port, label="listen_port", allow_zero=True)
        self.model_aliases = dict(model_aliases or {})
        self.request_timeout_s = request_timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.tunnels = list(tunnels)
        self.metrics = BridgeMetrics()
        self._metrics_lock = threading.Lock()
        # trust_env=False guarantees loopback bridge traffic never touches host HTTP/SOCKS proxies.
        self._client = httpx.Client(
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
                    resp = bridge._client.get("/v1/models", timeout=5.0)
                    if resp.status_code == 200:
                        upstream_ok = True
                        data = resp.json()
                        if isinstance(data, dict) and isinstance(data.get("data"), list):
                            upstream_models = [
                                str(item.get("id"))
                                for item in data["data"]
                                if isinstance(item, dict) and item.get("id")
                            ]
                    else:
                        upstream_error = f"HTTP {resp.status_code}"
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

                content_length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(content_length) if content_length > 0 else b""
                content_type = self.headers.get("Content-Type", "")
                fwd_body, is_stream, _ = rewrite_request_model_payload(
                    raw_body,
                    content_type=content_type,
                    model_aliases=bridge.model_aliases,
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
        self._client.close()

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
        "--request-timeout-s",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_S,
        help="Upstream read/write timeout per inference request in seconds.",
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
    if args.session:
        ca_bundle = resolve_certifi_bundle(colab_bin=args.colab_bin)
        verify_colab_session_exists(
            session=args.session,
            colab_bin=args.colab_bin,
            colab_config=args.colab_config,
            ca_bundle=ca_bundle,
        )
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
        listen_host=listen_host,
        listen_port=args.listen_port,
        model_aliases=model_aliases,
        request_timeout_s=args.request_timeout_s,
        tunnels=tunnels,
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
            "upstream_url": upstream_url,
            "model_aliases": model_aliases,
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
