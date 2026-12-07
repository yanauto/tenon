from __future__ import annotations

import io
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_EXTENSIONS: tuple[str, ...] = (
    "defensive-bash-guard.ts",
    "loop-breaker-tree.ts",
    "verification-gate.ts",
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def default_pi_tenon_package_dir() -> Path:
    """Resolve `<repo>/packages/pi-tenon` relative to this module."""
    return Path(__file__).resolve().parents[3] / "packages" / "pi-tenon"


def resolve_pi_binary(explicit: str | None = None) -> str:
    """Locate the installed `@earendil-works/pi-coding-agent` (`pi`) CLI binary."""
    if explicit:
        return explicit
    env_bin = os.environ.get("TENON_PI_BIN", "").strip()
    if env_bin:
        return env_bin
    on_path = shutil.which("pi")
    if on_path:
        return on_path
    user_local = Path.home() / ".local" / "bin" / "pi"
    if user_local.is_file() and os.access(user_local, os.X_OK):
        return str(user_local)
    raise FileNotFoundError(
        "Unable to locate the `pi` binary (`@earendil-works/pi-coding-agent`). "
        "Install it or set TENON_PI_BIN."
    )


class PiBridgeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    model_id: str
    api_key: str = "tenon-local"
    provider_id: str = "tenon-openai"
    pi_bin: str | None = None
    package_dir: Path = Field(default_factory=default_pi_tenon_package_dir)
    use_pi_tenon: bool = True
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS
    enable_skills: bool = True
    tools: tuple[str, ...] = ("read", "bash", "edit", "write")
    thinking_level: Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"] = "off"
    reasoning: bool = False
    context_window: int = 32768
    max_tokens: int = 2048
    timeout_s: int = 480
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    append_system_prompt: str | None = None
    persist_session_dir: Path | None = None
    env_overrides: dict[str, str] = Field(default_factory=dict)


class PiToolCallTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_call_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False
    result_text: str = ""
    duration_ms: int | None = None


class PiGuardBlockEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    category: str
    reason: str
    command_preview: str | None = None
    target_path: str | None = None


class PiLoopEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    branch_depth: int
    checkpoint_entry_id: str | None = None
    compacted_entry_ids: list[str] = Field(default_factory=list)
    triggers: list[dict[str, Any]] = Field(default_factory=list)


class PiRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exit_code: int
    timed_out: bool = False
    settled: bool = False
    aborted: bool = False
    turns: int = 0
    final_assistant_text: str = ""
    tool_calls: list[PiToolCallTrace] = Field(default_factory=list)
    bash_guard_blocks: list[PiGuardBlockEvent] = Field(default_factory=list)
    loop_breaker_events: list[PiLoopEvent] = Field(default_factory=list)
    loop_checkpoints: list[dict[str, Any]] = Field(default_factory=list)
    verification_reports: list[dict[str, Any]] = Field(default_factory=list)
    final_verification_passed: bool | None = None
    git_diff: str = ""
    stderr: str = ""
    raw_events: list[dict[str, Any]] = Field(default_factory=list)


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def write_isolated_agent_dir(agent_dir: Path, config: PiBridgeConfig) -> None:
    """Create an ephemeral `--agent-dir` with isolated `models.json` and `settings.json`."""
    agent_dir.mkdir(parents=True, exist_ok=True)
    supports_reasoning_effort = config.thinking_level != "off"
    model_entry: dict[str, Any] = {
        "id": config.model_id,
        "name": config.model_id,
        "reasoning": config.reasoning or supports_reasoning_effort,
        "input": ["text"],
        "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0,
        },
        "contextWindow": config.context_window,
        "maxTokens": config.max_tokens,
    }
    if config.sampling_params:
        model_entry["samplingParams"] = dict(config.sampling_params)

    models_payload = {
        "providers": {
            config.provider_id: {
                "name": "Tenon OpenAI-Compatible Endpoint",
                "baseUrl": config.base_url.rstrip("/"),
                "api": "openai-completions",
                "apiKey": config.api_key,
                "authHeader": True,
                "compat": {
                    "supportsStore": False,
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": supports_reasoning_effort,
                    "supportsUsageInStreaming": False,
                    "maxTokensField": "max_tokens",
                },
                "models": [model_entry],
            }
        }
    }
    (agent_dir / "models.json").write_text(
        json.dumps(models_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    settings_payload = {
        "quietStartup": True,
        "defaultProjectTrust": "no",
    }
    (agent_dir / "settings.json").write_text(
        json.dumps(settings_payload, indent=2) + "\n",
        encoding="utf-8",
    )


def build_pi_command(
    config: PiBridgeConfig,
    agent_dir: Path,
    prompt: str,
) -> list[str]:
    pi_bin = resolve_pi_binary(config.pi_bin)
    pkg_dir = config.package_dir.resolve()

    cmd = [
        pi_bin,
        "--mode",
        "json",
        "--offline",
        "--no-mcp",
        "--no-context-files",
        "--no-themes",
        "--no-prompt-templates",
        "--no-extensions",
        "--no-skills",
        "--no-approve",
        "--agent-dir",
        str(agent_dir),
        "--provider",
        config.provider_id,
        "--model",
        config.model_id,
        "--thinking",
        config.thinking_level,
    ]
    if config.persist_session_dir is not None:
        config.persist_session_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--session-dir", str(config.persist_session_dir)])
    else:
        cmd.append("--no-session")

    if config.tools:
        # Include tenon_verify_patch only when pi-tenon's verification-gate extension is loaded.
        active_tools = list(config.tools)
        if (
            config.use_pi_tenon
            and "verification-gate.ts" in config.extensions
            and "tenon_verify_patch" not in active_tools
        ):
            active_tools.append("tenon_verify_patch")
        cmd.extend(["--tools", ",".join(active_tools)])
    else:
        cmd.append("--no-tools")

    if config.use_pi_tenon:
        for ext_name in config.extensions:
            ext_path = pkg_dir / "extensions" / ext_name
            if not ext_path.is_file():
                raise FileNotFoundError(f"Pi extension not found: {ext_path}")
            cmd.extend(["-e", str(ext_path)])

        if config.enable_skills:
            skills_dir = pkg_dir / "skills"
            if not skills_dir.is_dir():
                raise FileNotFoundError(f"Pi skills directory not found: {skills_dir}")
            cmd.extend(["--skill", str(skills_dir)])

    if config.append_system_prompt:
        cmd.extend(["--append-system-prompt", config.append_system_prompt])

    cmd.extend(["--", prompt])
    return cmd


def build_pi_env(config: PiBridgeConfig, agent_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PI_CODING_AGENT_DIR"] = str(agent_dir)
    env["PI_OFFLINE"] = "1"
    env["PI_SKIP_VERSION_CHECK"] = "1"
    env["SEMGREP_ENABLE_VERSION_CHECK"] = "0"
    env["SEMGREP_SEND_METRICS"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    if _is_loopback_url(config.base_url):
        # Strip ambient proxies so loopback mock/tunnel traffic stays local.
        for key in _PROXY_ENV_KEYS:
            env.pop(key, None)
        env["NO_PROXY"] = "127.0.0.1,localhost,::1"
        env["no_proxy"] = "127.0.0.1,localhost,::1"

    env.update(config.env_overrides)
    return env


def parse_pi_jsonl_events(stdout: str) -> list[dict[str, Any]]:
    """Parse Pi `--mode json` strict LF-delimited JSONL without splitting on U+2028/U+2029."""
    events: list[dict[str, Any]] = []
    for raw_line in stdout.split("\n"):
        line = raw_line.rstrip("\r").strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(p for p in parts if p)


def _capture_git_diff(cwd: Path) -> str:
    if not (cwd / ".git").exists():
        return ""
    proc = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else ""


def run_pi_headless(
    cwd: str | Path,
    prompt: str,
    config: PiBridgeConfig,
) -> PiRunResult:
    """Execute real headless Pi (`--mode json`) against an OpenAI-compatible server in `cwd`."""
    work_dir = Path(cwd).resolve()
    if not work_dir.is_dir():
        raise FileNotFoundError(f"Workspace directory does not exist: {work_dir}")

    with tempfile.TemporaryDirectory(prefix="tenon_pi_agent_") as tmp_agent:
        agent_dir = Path(tmp_agent)
        write_isolated_agent_dir(agent_dir, config)
        cmd = build_pi_command(config, agent_dir, prompt)
        env = build_pi_env(config, agent_dir)

        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=config.timeout_s,
                check=False,
            )
            exit_code = proc.returncode
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )

    events = parse_pi_jsonl_events(stdout)
    turns = 0
    settled = False
    aborted = False
    final_assistant_text = ""
    tool_starts: dict[str, dict[str, Any]] = {}
    tool_calls: list[PiToolCallTrace] = []
    bash_guard_blocks: list[PiGuardBlockEvent] = []
    loop_events: list[PiLoopEvent] = []
    loop_checkpoints: list[dict[str, Any]] = []
    verification_reports: list[dict[str, Any]] = []

    for ev in events:
        ev_type = ev.get("type")
        if ev_type == "turn_start":
            turns += 1
        elif ev_type == "agent_settled":
            settled = True
            aborted = bool(ev.get("aborted", False))
        elif ev_type == "message_end":
            msg = ev.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                txt = _extract_text_blocks(msg.get("content"))
                if txt.strip():
                    final_assistant_text = txt
        elif ev_type == "tool_execution_start":
            call_id = str(ev.get("toolCallId") or "")
            if call_id:
                tool_starts[call_id] = {
                    "tool_name": str(ev.get("toolName") or ""),
                    "args": ev.get("args") if isinstance(ev.get("args"), dict) else {},
                }
        elif ev_type == "tool_execution_end":
            call_id = str(ev.get("toolCallId") or "")
            start_meta = tool_starts.get(call_id, {})
            result_obj = ev.get("result")
            res_text = ""
            if isinstance(result_obj, dict):
                res_text = _extract_text_blocks(result_obj.get("content"))
            elif isinstance(result_obj, str):
                res_text = result_obj
            tool_calls.append(
                PiToolCallTrace(
                    tool_call_id=call_id,
                    tool_name=str(ev.get("toolName") or start_meta.get("tool_name") or ""),
                    args=start_meta.get("args", {}),
                    is_error=bool(ev.get("isError", False)),
                    result_text=res_text,
                    duration_ms=(
                        int(ev["durationMs"])
                        if isinstance(ev.get("durationMs"), (int, float))
                        else None
                    ),
                )
            )
        elif ev_type == "entry_appended":
            entry = ev.get("entry")
            if not isinstance(entry, dict) or entry.get("type") != "custom":
                continue
            custom_type = entry.get("customType")
            data = entry.get("data")
            if not isinstance(data, dict):
                continue
            if custom_type == "tenon:bash-guard":
                bash_guard_blocks.append(
                    PiGuardBlockEvent(
                        tool_name=str(data.get("toolName") or ""),
                        category=str(data.get("category") or "unknown"),
                        reason=str(data.get("reason") or ""),
                        command_preview=(
                            str(data["commandPreview"])
                            if data.get("commandPreview") is not None
                            else None
                        ),
                        target_path=(
                            str(data["targetPath"]) if data.get("targetPath") is not None else None
                        ),
                    )
                )
            elif custom_type == "tenon:loop-event":
                loop_events.append(
                    PiLoopEvent(
                        turn_index=int(data.get("turnIndex", 0)),
                        branch_depth=int(data.get("branchDepth", 0)),
                        checkpoint_entry_id=(
                            str(data["checkpointEntryId"])
                            if data.get("checkpointEntryId") is not None
                            else None
                        ),
                        compacted_entry_ids=[str(x) for x in (data.get("compactedEntryIds") or [])],
                        triggers=[t for t in (data.get("triggers") or []) if isinstance(t, dict)],
                    )
                )
            elif custom_type == "tenon:loop-checkpoint":
                loop_checkpoints.append(data)
            elif custom_type == "tenon:verification-gate":
                verification_reports.append(data)

    final_verify = bool(verification_reports[-1].get("passed")) if verification_reports else None

    return PiRunResult(
        exit_code=exit_code,
        timed_out=timed_out,
        settled=settled,
        aborted=aborted,
        turns=turns,
        final_assistant_text=final_assistant_text,
        tool_calls=tool_calls,
        bash_guard_blocks=bash_guard_blocks,
        loop_breaker_events=loop_events,
        loop_checkpoints=loop_checkpoints,
        verification_reports=verification_reports,
        final_verification_passed=final_verify,
        git_diff=_capture_git_diff(work_dir),
        stderr=stderr,
        raw_events=events,
    )


DEFAULT_CONTAINER_SYNC_TIMEOUT_S = 240


def _podman_prefix(ssh_host: str | None) -> list[str]:
    if ssh_host:
        return ["ssh", "-o", "BatchMode=yes", ssh_host, "podman"]
    return ["podman"]


def _safe_extract_tar_bytes(tar_bytes: bytes, dest_dir: Path) -> None:
    """Extract container repo tar stream strictly inside dest_dir, blocking path/symlink escapes."""
    dest_root = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            member_path = (dest_root / member.name).resolve()
            member_path.relative_to(dest_root)
            if member.issym() or member.islnk():
                link_target = Path(member.linkname)
                if link_target.is_absolute():
                    continue
                resolved_link = (member_path.parent / link_target).resolve()
                try:
                    resolved_link.relative_to(dest_root)
                except ValueError:
                    continue
            tf.extract(member, path=dest_root, filter="tar")


def run_container_task(
    *,
    container: str,
    workdir: str,
    prompt: str,
    backend_url: str | None,
    model: str | None,
    ssh_host: str | None = None,
    cve_id: str | None = None,
    timeout_s: int = 480,
    sync_timeout_s: int = DEFAULT_CONTAINER_SYNC_TIMEOUT_S,
    max_tokens: int = 2048,
    thinking_level: Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"] = "off",
    reasoning: bool = False,
    run_local_tests: bool = False,
    use_pi_tenon: bool = True,
    keep_host_safety_guard: bool = True,
    sampling_params: dict[str, Any] | None = None,
    pi_bin: str | None = None,
) -> dict[str, Any]:
    """Run headless `pi-tenon` on a PatchEval container checkout and write `/workspace/fix.patch`.

    Streams the container's git repository via `podman exec ... tar` into a local temp directory
    (zero host volume mounts, zero disk footprint on remote `ssh_host`), runs real `pi` with all
    Tenon defensive extensions against the loopback vLLM `backend_url`, and pipes the resulting
    unified diff back into `container:/workspace/fix.patch`.
    """
    if not backend_url:
        raise ValueError("`backend_url` is required for `tenon.pi_bridge.run_container_task`.")
    if not _is_loopback_url(backend_url):
        raise ValueError(
            f"Refusing non-loopback backend_url in run_container_task: {backend_url!r}"
        )
    if not model:
        raise ValueError("`model` is required for `tenon.pi_bridge.run_container_task`.")

    prefix = _podman_prefix(ssh_host)
    with tempfile.TemporaryDirectory(prefix="tenon_pi_container_") as tmp_dir:
        local_repo = Path(tmp_dir) / "repo"
        local_repo.mkdir(parents=True, exist_ok=True)

        if ssh_host:
            export_cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=4",
                ssh_host,
                f"podman exec {shlex.quote(container)} tar -C {shlex.quote(workdir)} -czf - .",
            ]
        else:
            export_cmd = [*prefix, "exec", container, "tar", "-C", workdir, "-czf", "-", "."]

        export_proc = subprocess.run(
            export_cmd,
            capture_output=True,
            timeout=sync_timeout_s,
            check=False,
        )
        if export_proc.returncode != 0:
            err = export_proc.stderr.decode("utf-8", errors="replace").strip()[:500]
            raise RuntimeError(f"Failed to stream repo from container {container}: {err}")

        _safe_extract_tar_bytes(export_proc.stdout, local_repo)

        env_overrides: dict[str, str] = {}
        host_safety_guard = use_pi_tenon or keep_host_safety_guard
        resolved_sampling = dict(sampling_params) if sampling_params else {}
        if use_pi_tenon:
            env_overrides["TENON_VERIFY_REQUIRE_PATCH"] = "1"
            env_overrides["TENON_VERIFY_MAX_RETRIES"] = "2"
            if not run_local_tests:
                env_overrides["TENON_SKIP_LOCAL_TESTS"] = "1"
            cfg = PiBridgeConfig(
                base_url=backend_url,
                model_id=model,
                pi_bin=pi_bin,
                use_pi_tenon=True,
                thinking_level=thinking_level,
                reasoning=reasoning,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                sampling_params=resolved_sampling,
                env_overrides=env_overrides,
            )
        elif keep_host_safety_guard:
            # Ablate loop-breaker, verification-gate, and all skills while keeping
            # defensive-bash-guard active so host Mac filesystem/network stay protected.
            cfg = PiBridgeConfig(
                base_url=backend_url,
                model_id=model,
                pi_bin=pi_bin,
                use_pi_tenon=True,
                extensions=("defensive-bash-guard.ts",),
                enable_skills=False,
                thinking_level=thinking_level,
                reasoning=reasoning,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                sampling_params=resolved_sampling,
                env_overrides={},
            )
        else:
            cfg = PiBridgeConfig(
                base_url=backend_url,
                model_id=model,
                pi_bin=pi_bin,
                use_pi_tenon=False,
                thinking_level=thinking_level,
                reasoning=reasoning,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                sampling_params=resolved_sampling,
                env_overrides={},
            )
        result = run_pi_headless(local_repo, prompt, cfg)

        patch_text = result.git_diff
        if patch_text.strip():
            if ssh_host:
                write_cmd = [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    ssh_host,
                    f"podman exec -i {shlex.quote(container)} sh -c 'cat > /workspace/fix.patch'",
                ]
            else:
                write_cmd = [
                    *prefix,
                    "exec",
                    "-i",
                    container,
                    "sh",
                    "-c",
                    "cat > /workspace/fix.patch",
                ]
            write_proc = subprocess.run(
                write_cmd,
                input=patch_text.encode("utf-8"),
                capture_output=True,
                timeout=30,
                check=False,
            )
            if write_proc.returncode != 0:
                err = write_proc.stderr.decode("utf-8", errors="replace").strip()[:500]
                raise RuntimeError(f"Failed to write /workspace/fix.patch into {container}: {err}")

    return {
        "cve_id": cve_id,
        "use_pi_tenon": use_pi_tenon,
        "host_safety_guard": host_safety_guard,
        "timeout_s": timeout_s,
        "max_tokens": max_tokens,
        "thinking_level": thinking_level,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "settled": result.settled,
        "turns": result.turns,
        "tool_calls_count": len(result.tool_calls),
        "bash_guard_blocks": [b.model_dump() for b in result.bash_guard_blocks],
        "loop_breaker_events": [e.model_dump() for e in result.loop_breaker_events],
        "verification_reports": result.verification_reports,
        "final_verification_passed": result.final_verification_passed,
        "patch_bytes": len(patch_text.encode("utf-8")),
    }
